"""
Kaza sınıflandırıcısını sistemdeki gibi (COCO araç tespiti + araç kümeleri + sınıflandırıcı) ölçer.
Her bölgenin her turdaki olasılığı kaydedilir; eşik seçimi kayıttan yapılır.

  ACCIDENT doğrulama/test videoları (çarpışma anı ve kutusu bilinir):
    python egitim/kaza_sinif_olc.py kayit --zip veri/accident.zip --bolum val
           --model runs/classify/egitim_kosulari/kaza_cls2/weights/best.pt --cikti egitim_kosulari/kaza_val.json
  MOBESE trafik videoları (kompozitorov_kirmizi_2016'da 14,3 sn'de gerçek kaza var, diğerlerinde yok):
    python egitim/kaza_sinif_olc.py kayit --trafik --model ... --cikti egitim_kosulari/kaza_trafik.json
  Eşik arama:
    python egitim/kaza_sinif_olc.py ara --kayit egitim_kosulari/kaza_val.json egitim_kosulari/kaza_trafik.json
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import sys
import tempfile
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GERCEK_KAZALAR = {"kompozitorov_kirmizi_2016": 14.3}
# kompozitorov_kavsak: iki kaza ve sonrası (hasarlı araçlar, kurgulu) videonun çoğunda görünüyor;
# kazasız sayılamaz, yanlış alarm ölçümüne katılmaz.
BELIRSIZ = {"kompozitorov_kavsak"}


def video_kaydi(tespit, sinif, yol, en_uzun, adim, conf=0.25, arac_guven=0.3, imgsz=960):
    sinif.sahne_degisti()
    sinif._olaylar.clear()
    c = cv2.VideoCapture(yol)
    son_t, kayit, hw = -1.0, [], None
    while True:
        ok, f = c.read()
        if not ok:
            break
        t = c.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t > en_uzun:
            break
        if t - son_t < adim - 1e-3:
            continue
        son_t = t
        o = 1920 / max(f.shape[:2])
        if o < 1:
            f = cv2.resize(f, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
        hw = f.shape[:2]
        r = tespit.predict(f, classes=[2, 3, 5, 7], conf=conf, imgsz=imgsz, verbose=False, half=True)[0]
        sinif.guncelle(t, f, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
        araclar = [list(map(int, k)) for k, g in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) if g >= arac_guven]
        kayit.append((t, [(list(map(int, k)), p) for k, p in sinif._son_ham], araclar))
    c.release()
    return kayit, hw


def kayit_al(a):
    from egitim.kaza_veri_hazirla import bolum
    from ihlal.cikarim import model_yukle      # GOZCU_ONNX_KLASOR verilirse ONNX (exe'deki gibi)
    from ihlal.kaza_siniflandirici import KazaSinifAyarlari, KazaSiniflandirici
    tespit = model_yukle("yolo26s.pt")
    # küçük bölgeler de kaydedilir (eşik kayıttan seçilir); karar yok, yalnızca olasılık
    sinif = KazaSiniflandirici(a.model, ayarlar=KazaSinifAyarlari(pencere=1, esik=2.0, min_boy_orani=0.04,
                                                                  en_fazla_bolge=20, durus_dogrulama=False,
                                                                  aralik_s=a.aralik, min_guven=a.min_guven,
                                                                  tta=a.tta))
    sonuc = []
    if a.trafik:
        for v in sorted(glob.glob("videolar/mobese/*")):
            ad = os.path.splitext(os.path.basename(v))[0]
            kayit, hw = video_kaydi(tespit, sinif, v, a.en_uzun, a.adim, a.conf, a.min_guven, a.imgsz)
            sonuc.append({"video": ad, "kaza_t": GERCEK_KAZALAR.get(ad), "kaza_kutu": None, "hw": hw, "kayit": kayit})
            print(ad, len(kayit), flush=True)
    else:
        z = zipfile.ZipFile(a.zip)
        satirlar = list(csv.DictReader(io.TextIOWrapper(z.open("metadata-real.csv"), encoding="utf-8")))
        gecici = tempfile.mkdtemp(prefix="kazaolc_")
        satirlar = [s for s in satirlar if bolum(os.path.basename(s["path"])) == a.bolum]
        if a.sinir:
            satirlar = satirlar[:a.sinir]
        for s in satirlar:
            yol = os.path.join(gecici, "v.mp4")
            with z.open(s["path"]) as kaynak, open(yol, "wb") as hedef:
                while parca := kaynak.read(1 << 22):
                    hedef.write(parca)
            kayit, hw = video_kaydi(tespit, sinif, yol, a.en_uzun, a.adim, a.conf, a.min_guven, a.imgsz)
            os.remove(yol)
            if hw is None:
                continue
            h, w = hw
            kutu = [float(s["x1"]) * w, float(s["y1"]) * h, float(s["x2"]) * w, float(s["y2"]) * h]
            sonuc.append({"video": s["path"], "kaza_t": float(s["accident_time"]), "kaza_kutu": kutu,
                          "hw": hw, "kayit": kayit})
            print(s["path"], len(kayit), flush=True)
    json.dump(sonuc, open(a.cikti, "w"))


def kesisir(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def alarmlar(video, esik, pencere, min_oran=0.0, tekrar=10.0):
    """Kayıttan, sistemdeki bölge eşleştirmesiyle alarmları üretir: [(t, kutu)]."""
    bolgeler, olaylar = [], []          # bolge: [merkez, boy, olasılıklar, son_t]
    for t, liste, *_ in video["kayit"]:
        for kutu, p in liste:
            if min_oran and (kutu[2] - kutu[0]) < min_oran * min(video["hw"]):
                continue
            m = np.array([(kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2])
            boy = kutu[3] - kutu[1]
            b = min(bolgeler, key=lambda x: np.linalg.norm(x[0] - m), default=None)
            if b is None or np.linalg.norm(b[0] - m) > max(b[1], boy) or b[3] == t:
                b = [m, boy, [], t]
                bolgeler.append(b)
            b[0], b[1], b[3] = m, boy, t
            b[2].append(p)
            son = b[2][-pencere:]
            if len(son) == pencere and sum(son) / pencere >= esik:
                if not any(t - t0 < tekrar and np.linalg.norm(m0 - m) < 2 * boy for t0, m0, _ in olaylar):
                    olaylar.append((t, m, kutu))
        bolgeler = [b for b in bolgeler if t - b[3] <= 1.0]
    return [(t, k) for t, _, k in olaylar]


def dogrula(video, alarm_listesi, ayar):
    """Kayıttaki araç kutularıyla duruş doğrulaması (ihlal.kaza_siniflandirici.durus_dogrulandi)."""
    from ihlal.kaza_siniflandirici import durus_dogrulandi
    G = [(r[0], np.array(r[2] if len(r) > 2 else [], float).reshape(-1, 4)) for r in video["kayit"]]
    sonuc = []
    for t0, kutu in alarm_listesi:
        for i, (t, _) in enumerate(G):
            if t <= t0 or t - t0 > ayar.dogrulama_s:
                continue
            gecmis = [g for g in G[:i + 1] if t - g[0] <= ayar.dogrulama_s + 3.0]
            if durus_dogrulandi(gecmis, t0, kutu, t, ayar):
                sonuc.append((t0, kutu))
                break
    return sonuc


def tekillestir(al, tekrar=10.0):
    sonuc = []
    for t, k in al:
        m = np.array([(k[0] + k[2]) / 2, (k[1] + k[3]) / 2])
        if not any(t - t0 < tekrar and np.linalg.norm(m - np.array([(k0[0] + k0[2]) / 2, (k0[1] + k0[3]) / 2]))
                   < 2 * (k[3] - k[1]) for t0, k0 in sonuc):
            sonuc.append((t, k))
    return sonuc


def ara(a):
    from ihlal.kaza_siniflandirici import KazaSinifAyarlari
    ayar = KazaSinifAyarlari()
    veriler = [v for f in a.kayit for v in json.load(open(f))]
    accident = [v for v in veriler if v["kaza_kutu"] is not None]
    trafik = [v for v in veriler if v["kaza_kutu"] is None and v["video"] not in BELIRSIZ]
    print(f"{len(accident)} ACCIDENT videosu, {len(trafik)} trafik videosu")

    def uret(v, esik, pencere, min_oran, dog):
        if not dog:
            return alarmlar(v, esik, pencere, min_oran)
        # doğrulamada tekrar bastırması yalnızca doğrulanmış olaylara uygulanır (sistemdeki gibi)
        return tekillestir(dogrula(v, alarmlar(v, esik, pencere, min_oran, tekrar=0.0), ayar))

    for dog in ((False, True) if a.dogrulama else (False,)):
        for min_oran in a.min_oran:
            for pencere in (1, 2, 4):
                for esik in (0.5, 0.7, 0.8, 0.9, 0.95, 0.97):
                    bulunan = once = 0
                    for v in accident:
                        al = uret(v, esik, pencere, min_oran, dog)
                        bulunan += any(v["kaza_t"] - 0.5 <= t <= v["kaza_t"] + 4 and kesisir(k, v["kaza_kutu"])
                                       for t, k in al)
                        once += sum(1 for t, _ in al if t < v["kaza_t"] - 0.5)
                    tr_yanlis = tr_dogru = 0
                    for v in trafik:
                        for t, _ in uret(v, esik, pencere, min_oran, dog):
                            if v["kaza_t"] is not None and v["kaza_t"] - 1 <= t <= v["kaza_t"] + 5:
                                tr_dogru = 1
                            else:
                                tr_yanlis += 1
                    print(f"{'DURUS ' if dog else '      '}bolge>={min_oran:.2f} pencere={pencere} esik={esik:.2f}: "
                          f"ACCIDENT bulunan={bulunan}/{len(accident)} kazadan_once_alarm={once} | "
                          f"trafik yanlis={tr_yanlis} kompozitorov_2016_kaza={tr_dogru}", flush=True)


def main():
    p = argparse.ArgumentParser()
    alt = p.add_subparsers(dest="komut", required=True)
    k = alt.add_parser("kayit")
    k.add_argument("--zip", default="veri/accident.zip")
    k.add_argument("--bolum", default="val")
    k.add_argument("--trafik", action="store_true")
    k.add_argument("--model", required=True)
    k.add_argument("--adim", type=float, default=0.12)
    k.add_argument("--en-uzun", type=float, default=120.0)
    k.add_argument("--sinir", type=int, default=0)
    k.add_argument("--conf", type=float, default=0.25, help="araç tespit eşiği")
    k.add_argument("--min-guven", type=float, default=0.3, help="bölge ve duruş için araç güveni")
    k.add_argument("--aralik", type=float, default=0.16, help="modelin eğitildiği kanal aralığı (sn)")
    k.add_argument("--imgsz", type=int, default=960, help="araç tespit boyutu (sistem 1280)")
    k.add_argument("--tta", action="store_true", help="aynalanmış bölgeyle ortalama")
    k.add_argument("--cikti", required=True)
    r = alt.add_parser("ara")
    r.add_argument("--kayit", nargs="+", required=True)
    r.add_argument("--dogrulama", action="store_true", help="duruş doğrulamalı sonuçları da yaz")
    r.add_argument("--min-oran", type=float, nargs="+", default=[0.08])
    a = p.parse_args()
    kayit_al(a) if a.komut == "kayit" else ara(a)


if __name__ == "__main__":
    main()
