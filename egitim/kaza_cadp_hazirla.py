"""
CADP (sabit kamera kaza videoları) -> kaza sınıflandırıcısı için ek EĞİTİM örnekleri.

CADP her kazanın yalnızca video bölümünü verir (başlangıç - bitiş sn); çarpışma anı ve yeri yok. Bölümde bir
kaza olduğu kesin olduğundan an ve yer, eldeki modelin (modeller/kaza.pt) en emin olduğu bölgeden bulunur:
  kaza   : o bölgeyle örtüşen kümeler, tepe anından 0,7 sn önce ile 1,3 sn sonrası (olasılığı 0,2'den yüksek
           olanlar: modelin emin olmadığı komşu kareler de girer)
  normal : tepe anından en az 2 sn önceki kümeler
Tepe olasılığı --min-tepe altındaysa bölüm atlanır.

Sızıntı önlemi: ACCIDENT ile ortak YouTube videoları hiç kullanılmaz; kalan bölümlerden de görüntüsü ACCIDENT
doğrulama/test kliplerine benzeyenler (dHash) atılır. Ölçüm verisi değişmez.

  python egitim/kaza_cadp_hazirla.py --cadp veri/cadp --zip veri/accident.zip --cikti veri/kaza/cadp
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import tarfile
import tempfile
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egitim.kaza_veri_hazirla import ARAC_SINIFLARI, bolum  # noqa: E402
from ihlal.kavga import bolge_kutusu  # noqa: E402
from ihlal.kaza_siniflandirici import ARALIK_S, BOLGE_KAT, BOYUT, MIN_BOLGE_ORANI, arac_kumeleri  # noqa: E402

EN_UZUN_S = 30.0       # bölümün en fazla bu kadarı
HASH_ESIK = 45       # 256 bitte; ACCIDENT ile ortak 28 videoda en yakın kare 1-37, ilgisizlerin çoğunda 50+ (03.12)


def dhash(f) -> np.ndarray:
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
    h, w = g.shape
    g = cv2.resize(g[int(h * .15):int(h * .85), int(w * .15):int(w * .85)], (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits(g[:, 1:] > g[:, :-1])


def olcum_hashleri(zip_yolu: str, satirlar) -> np.ndarray:
    z, out = zipfile.ZipFile(zip_yolu), []
    yol = os.path.join(tempfile.mkdtemp(prefix="cadp_h_"), "v.mp4")
    for s in satirlar:
        if bolum(os.path.basename(s["path"])) == "train":
            continue
        with z.open(s["path"]) as k, open(yol, "wb") as hedef:
            hedef.write(k.read())
        c, i = cv2.VideoCapture(yol), 0
        adim = max(1, int(round(c.get(cv2.CAP_PROP_FPS) or 25)))
        while c.grab():
            if i % adim == 0:
                ok, f = c.retrieve()
                if ok:
                    out.append(dhash(f))
            i += 1
        c.release()
    return np.array(out)


def ortusme(a, b) -> float:
    """IoU."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cadp", required=True, help="segments.tar.gz ve stage1.json klasörü")
    p.add_argument("--zip", required=True, help="ACCIDENT arşivi (sızıntı denetimi)")
    p.add_argument("--cikti", required=True)
    p.add_argument("--model", default="modeller/kaza.pt")
    p.add_argument("--min-tepe", type=float, default=0.9)
    p.add_argument("--sinir", type=int, default=0, help="en fazla bu kadar video (deneme)")
    a = p.parse_args()
    from ultralytics import YOLO
    random.seed(0)
    tespit, sinif = YOLO("yolo26s.pt"), YOLO(a.model)
    kaza_no = next(i for i, n in sinif.names.items() if n == "kaza")
    etiket = json.load(open(os.path.join(a.cadp, "stage1.json"), encoding="utf-8"))
    satirlar = list(csv.DictReader(io.TextIOWrapper(zipfile.ZipFile(a.zip).open("metadata-real.csv"), encoding="utf-8")))
    ortak = {os.path.basename(s["path"])[:11] for s in satirlar}
    hyol = os.path.join(a.cadp, "olcum_hash.npy")
    if not os.path.exists(hyol):
        np.save(hyol, olcum_hashleri(a.zip, satirlar))
    H = np.load(hyol)
    print("ölçüm kareleri", H.shape, flush=True)
    for s in ("kaza", "normal"):
        os.makedirs(os.path.join(a.cikti, "train", s), exist_ok=True)
    say = dict(video=0, bolum=0, ortak=0, benzer=0, emin_degil=0, kullanilan=0, kaza=0, normal=0)

    def bolum_isle(ad, no, kareler, dt):
        """kareler: dt aralıklı BGR kareler."""
        say["bolum"] += 1
        hs = np.array([dhash(f) for f in kareler[::6]])
        if min(int(np.unpackbits(H ^ q, axis=1).sum(1).min()) for q in hs) <= HASH_ESIK:
            say["benzer"] += 1
            return
        h, w = kareler[0].shape[:2]
        gri = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in kareler]
        aday = []                                       # (t, bölge, görüntü)
        for i in range(2, len(kareler)):
            k = tespit.predict(kareler[i], classes=ARAC_SINIFLARI, conf=0.15, imgsz=1280, verbose=False,
                               half=True)[0].boxes.xyxy.cpu().numpy()
            bolgeler = [bolge_kutusu(k[c], BOLGE_KAT, h, w) for c in arac_kumeleri(k)] if len(k) else []
            bolgeler = [b for b in bolgeler if b[2] - b[0] >= max(48, MIN_BOLGE_ORANI * min(h, w))]   # 48 px altı seçilmiyor
            for x1, y1, x2, y2 in sorted(bolgeler, key=lambda b: b[0] - b[2])[:16]:
                aday.append((i * dt, (x1, y1, x2, y2), cv2.merge(
                    [cv2.resize(gri[j][y1:y2, x1:x2], (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)
                     for j in (i - 2, i - 1, i)])))
        if not aday:
            say["emin_degil"] += 1
            return
        ol = []
        for i in range(0, len(aday), 64):
            ol += [float(r.probs.data[kaza_no]) for r in
                   sinif.predict([x[2] for x in aday[i:i + 64]], imgsz=BOYUT, verbose=False, half=True)]
        ti = int(np.argmax(ol))
        tt, tb = aday[ti][0], aday[ti][1]
        # tek karelik yüksek olasılık yanılma olabilir: aynı yerde, başka bir anda da kaza denmeli
        poz = [i for i, x in enumerate(aday) if tt - 0.7 <= x[0] <= tt + 1.3 and ol[i] >= 0.2
               and ortusme(x[1], tb) >= 0.35]
        if ol[ti] < a.min_tepe or not any(ol[i] >= 0.5 and aday[i][0] != tt for i in poz):
            say["emin_degil"] += 1
            return
        say["kullanilan"] += 1
        neg = [i for i, x in enumerate(aday) if x[0] <= tt - 2.0]
        for s, sec in (("kaza", poz), ("normal", random.sample(neg, min(6, len(neg))))):
            for i in sec:
                cv2.imwrite(os.path.join(a.cikti, "train", s, f"cadp_{ad}_{no}_{aday[i][0]:.2f}_{i}_{ol[i]:.2f}.jpg"),
                            aday[i][2], [cv2.IMWRITE_JPEG_QUALITY, 90])
                say[s] += 1

    def video_isle(ad, parcalar):
        bol = sorted((e["keyframes"][0]["frame"], e["keyframes"][-1]["frame"]) for e in etiket.get(ad + ".mp4", []))
        if ad in ortak:
            say["ortak"] += len(bol)
            return
        say["video"] += 1
        bas, biriken = 0.0, {n: [] for n in range(len(bol))}
        bitti, sonraki = set(), {}
        for yol in parcalar:
            c = cv2.VideoCapture(yol)
            fps, i = c.get(cv2.CAP_PROP_FPS) or 25.0, 0
            while c.grab():
                t = bas + i / fps
                i += 1
                f = None
                for n, (b, s) in enumerate(bol):
                    if b + 0.1 <= t <= min(s - 0.1, b + EN_UZUN_S) and t >= sonraki.get(n, 0) - 0.5 / fps:
                        if f is None:
                            ok, f = c.retrieve()
                            if not ok:
                                break
                            o = 1280 / max(f.shape[:2])
                            f = cv2.resize(f, None, fx=o, fy=o, interpolation=cv2.INTER_AREA) if o < 1 else f
                        biriken[n].append(f)
                        sonraki[n] = sonraki.get(n, t) + ARALIK_S
                    elif t > min(s, b + EN_UZUN_S) and n not in bitti:
                        bitti.add(n)
                        if len(biriken[n]) > 8:
                            bolum_isle(ad, n, biriken[n], ARALIK_S)
                        biriken[n] = []
            c.release()
            bas += i / fps
        for n in biriken:
            if n not in bitti and len(biriken[n]) > 8:
                bolum_isle(ad, n, biriken[n], ARALIK_S)

    gecici = tempfile.mkdtemp(prefix="cadp_")
    simdiki, parcalar = None, {}

    def kapat():
        if simdiki and parcalar:
            video_isle(simdiki, [parcalar[k] for k in sorted(parcalar)])
            for y in parcalar.values():
                os.remove(y)
            parcalar.clear()
            if say["video"] % 10 == 0:
                print(say, flush=True)

    with tarfile.open(os.path.join(a.cadp, "segments.tar.gz"), "r|gz") as t:
        for m in t:
            if not m.isfile() or not m.name.endswith(".mp4"):
                continue
            ad = m.name.split("/")[-2][:-4]
            if ad != simdiki:
                kapat()
                simdiki = ad
                if a.sinir and say["video"] >= a.sinir:
                    break
            if ad in ortak:                    # okunmaz, yalnızca sayılır
                if not parcalar.get(0):
                    parcalar[0] = os.path.join(gecici, "bos")
                    open(parcalar[0], "wb").close()
                continue
            no = int(m.name.rsplit("-", 1)[1][:-4])
            parcalar[no] = os.path.join(gecici, f"{no}.mp4")
            with open(parcalar[no], "wb") as hedef:
                hedef.write(t.extractfile(m).read())
        kapat()
    print("bitti", say)


if __name__ == "__main__":
    main()
