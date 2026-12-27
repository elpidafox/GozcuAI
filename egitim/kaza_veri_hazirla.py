"""
Kaza sınıflandırıcısı (YOLO26s-cls) için hareket görüntüleri: ACCIDENT veri seti (Kaggle picekl/accident).

ACCIDENT: 2027 gerçek trafik kamerası klibi; her klipte çarpışma anı (accident_time, sn), çarpışan
araçları saran kutu (x1, y1, x2, y2, kareye oranla) ve türü. Kaggle lisansı CC BY-NC-SA 4.0:
yalnızca ticari olmayan kullanım (bu nedenle kaza modeli ticari bir üründe bu haliyle kullanılamaz).

Zip açılmaz (17 GB): her video zip'ten geçici dosyaya çıkarılır, örnekleri üretilir, silinir.

Örnekler (sistemdeki gibi, bkz. ihlal/kaza_siniflandirici.py):
  bölge  : araç kümesini saran kutunun 1,6 katı kare (ihlal.kavga.bolge_kutusu)
  görüntü: (t - 2d, t - d, t) gri kareler üç kanala, d = 0,16 sn
  kaza   : çarpışma kutusu bölgesi, çarpışmadan 0,2 sn önce ile 1,5 sn sonrası arası (temas anı;
           daha sonrası duran araçtır, normalden ayırt edilemez)
  normal : (a) aynı bölge, çarpışmadan en az 2 sn önce
           (b) aynı videoda, çarpışmayla ÇAKIŞMAYAN araç kümeleri, çarpışma anı dahil her zaman
               (aynı sahne ve ışıkta olağan trafik: en zor olumsuz örnek)

Bölme video adına göre (karma): %80 eğitim, %10 doğrulama, %10 test.
--sentetik: aynı veri setinin CARLA benzetim klipleri (2211); hepsi eğitime gider, ölçüm gerçek videolarda kalır.

  python egitim/kaza_veri_hazirla.py --zip veri/accident.zip --cikti veri/kaza/cls2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import random
import sys
import tempfile
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ihlal.kavga import bolge_kutusu  # noqa: E402
from ihlal.kaza_siniflandirici import ARALIK_S, BOLGE_KAT, BOYUT, MIN_BOLGE_ORANI, arac_kumeleri  # noqa: E402

ARAC_SINIFLARI = [2, 3, 5, 7]   # COCO: otomobil, motosiklet, otobüs, kamyon


def bolum(ad: str) -> str:
    h = int(hashlib.md5(ad.encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


class Okuyucu:
    """Videoyu bir kez baştan sona okur, yalnızca istenen anların karelerini saklar."""

    def __init__(self, yol: str, gri_t: list[float], renk_t: list[float]):
        cap = cv2.VideoCapture(yol)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.sure = n / self.fps
        gi = {self.kare_no(t - k * ARALIK_S) for t in gri_t for k in (0, 1, 2)}
        ri = {self.kare_no(t) for t in renk_t}
        self.gri, self.renkli = {}, {}
        i = 0
        son = max(gi | ri, default=-1)
        while i <= son:
            ok, f = cap.read()
            if not ok:
                break
            if i in gi:
                self.gri[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if i in ri:
                self.renkli[i] = f
            i += 1
        cap.release()

    def kare_no(self, t: float) -> int:
        return int(round(t * self.fps))

    def renk(self, t: float):
        return self.renkli.get(self.kare_no(t))

    def hareket(self, t: float, bolge):
        kareler = [self.gri.get(self.kare_no(t - k * ARALIK_S)) for k in (2, 1, 0)]
        if any(k is None for k in kareler):
            return None
        x1, y1, x2, y2 = bolge
        return cv2.merge([cv2.resize(k[y1:y2, x1:x2], (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)
                          for k in kareler])


def kesisir(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def main():
    global ARALIK_S
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--sinir", type=int, default=0, help="en fazla bu kadar video (deneme için)")
    p.add_argument("--aralik", type=float, default=0.16, help="kanallar arası süre (sn)")
    p.add_argument("--sentetik", action="store_true",
                   help="metadata-synthetic.csv (CARLA, 2211 klip): hepsi eğitime, ad öneki sim_")
    p.add_argument("--min-bolge", type=float, default=MIN_BOLGE_ORANI,
                   help="normal örnek için en küçük bölge (kare kısa kenarına oran)")
    p.add_argument("--yalniz-kucuk", type=float, default=0.0,
                   help="yalnızca bu orandan küçük bölgelerden normal örnek üret (kaza ve 'önce' örnekleri yok); "
                        "ör. --min-bolge 0.05 --yalniz-kucuk 0.08: sistemin 29.11'de eklenen küçük bölgeleri")
    p.add_argument("--kume-adim", type=int, default=2, help="--kume-olumlu: kaza anlarından her kaçıncısı (1: 0,15 sn arayla)")
    p.add_argument("--kume-olumlu", action="store_true",
                   help="yalnızca kaza örneği üret, bölge sistemdeki gibi tespit edilen araç kümesinden: kaza anında "
                        "çarpışma kutusunun en az yarısını kapsayan küme bölgeleri (eğitimdeki kaza örnekleri elle "
                        "çizilmiş kutudan, sistemdekiler kümeden kesiliyor; kesim farkı öğrenilmesin)")
    a = p.parse_args()
    ARALIK_S = a.aralik
    from ultralytics import YOLO
    tespit = YOLO("yolo26s.pt")
    random.seed(0)
    z = zipfile.ZipFile(a.zip)
    meta = "metadata-synthetic.csv" if a.sentetik else "metadata-real.csv"
    satirlar = list(csv.DictReader(io.TextIOWrapper(z.open(meta), encoding="utf-8")))
    adlar = set(z.namelist())
    gecici = tempfile.mkdtemp(prefix="kaza_")
    say, islenen = {}, 0
    for s in satirlar:
        uye = s["rgb_path"] if a.sentetik else s["path"]
        if uye not in adlar:
            continue
        yol = os.path.join(gecici, "v.mp4")
        with z.open(uye) as kaynak, open(yol, "wb") as hedef:
            while parca := kaynak.read(1 << 22):
                hedef.write(parca)
        cap = cv2.VideoCapture(yol)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        sure = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()
        ta = float(s["accident_time"])
        kaza_t = list(np.arange(max(ta - 0.2, 2 * ARALIK_S + 0.01), min(ta + 1.5, sure - 0.05), 0.15))
        once = list(np.arange(2 * ARALIK_S + 0.05, ta - 2.0, 0.5))
        once = random.sample(once, min(4, len(once)))
        # olağan trafik kümeleri: çarpışma anı çevresi + videonun geri kalanı
        adaylar = [ta + d for d in (-0.2, 0.4, 1.0)] + list(np.arange(1.0, sure - 0.1, 3.0))
        adaylar = [t for t in adaylar if 2 * ARALIK_S < t < sure - 0.05]
        adaylar = random.sample(adaylar, min(9, len(adaylar)))
        if a.kume_olumlu:
            kaza_t = kaza_t[::a.kume_adim]        # varsayılan 0,3 sn arayla
            once, adaylar = [], []
        v = Okuyucu(yol, kaza_t + once + adaylar, adaylar + (kaza_t if a.kume_olumlu else []))
        os.remove(yol)
        if not v.gri:
            continue
        kaza_kutu = np.array([float(s["x1"]) * w, float(s["y1"]) * h, float(s["x2"]) * w, float(s["y2"]) * h])
        kaza_bolge = bolge_kutusu(kaza_kutu[None], BOLGE_KAT, h, w)
        b = "train" if a.sentetik else bolum(os.path.basename(uye))
        kok = ("sim_" if a.sentetik else "") + os.path.splitext(os.path.basename(uye))[0]

        def kaydet(img, sinif, etiket):
            if img is None:
                return
            d = os.path.join(a.cikti, b, sinif)
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f"{kok}_{etiket}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            say[(b, sinif)] = say.get((b, sinif), 0) + 1

        if a.kume_olumlu:
            ka = max((kaza_kutu[2] - kaza_kutu[0]) * (kaza_kutu[3] - kaza_kutu[1]), 1e-9)
            for t in kaza_t:
                fr = v.renk(t)
                if fr is None:
                    continue
                r = tespit.predict(fr, classes=ARAC_SINIFLARI, conf=0.15, imgsz=1280, verbose=False, half=True)[0]
                k = r.boxes.xyxy.cpu().numpy()
                for kume in arac_kumeleri(k) if len(k) else []:
                    bol = bolge_kutusu(k[kume], BOLGE_KAT, h, w)
                    if bol[2] - bol[0] < a.min_bolge * min(h, w):
                        continue
                    ix = max(0.0, min(bol[2], kaza_kutu[2]) - max(bol[0], kaza_kutu[0]))
                    iy = max(0.0, min(bol[3], kaza_kutu[3]) - max(bol[1], kaza_kutu[1]))
                    if ix * iy / ka >= 0.5:
                        kaydet(v.hareket(t, bol), "kaza", f"kc{t:.2f}_{kume[0]}")
            islenen += 1
            if islenen % 100 == 0:
                print(islenen, dict(sorted(say.items())), flush=True)
            if a.sinir and islenen >= a.sinir:
                break
            continue
        for t in kaza_t if not a.yalniz_kucuk else ():
            kaydet(v.hareket(t, kaza_bolge), "kaza", f"k{t:.2f}")
        for t in once if not a.yalniz_kucuk else ():
            kaydet(v.hareket(t, kaza_bolge), "normal", f"a{t:.2f}")
        for t in adaylar:
            fr = v.renk(t)
            if fr is None:
                continue
            r = tespit.predict(fr, classes=ARAC_SINIFLARI, conf=0.3, imgsz=960, verbose=False, half=True)[0]
            k = r.boxes.xyxy.cpu().numpy()
            if not len(k):
                continue
            uygun = []
            for kume in arac_kumeleri(k):
                bol = bolge_kutusu(k[kume], BOLGE_KAT, h, w)
                if bol[2] - bol[0] < a.min_bolge * min(h, w):
                    continue                      # sistem de bu kadar küçük bölgeye bakmaz
                if a.yalniz_kucuk and bol[2] - bol[0] >= a.yalniz_kucuk * min(h, w):
                    continue
                if (t > ta - 2.0) and kesisir(bol, kaza_bolge):
                    continue                      # çarpışmanın kendisi olabilir
                uygun.append((bol, kume[0]))
            for bol, no in random.sample(uygun, min(2, len(uygun))):
                kaydet(v.hareket(t, bol), "normal", f"r{t:.2f}_{no}")
        islenen += 1
        if islenen % 100 == 0:
            print(islenen, dict(sorted(say.items())), flush=True)
        if a.sinir and islenen >= a.sinir:
            break
    print("bitti", islenen, dict(sorted(say.items())))


if __name__ == "__main__":
    main()
