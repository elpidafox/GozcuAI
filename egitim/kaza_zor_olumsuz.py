"""
Kaza sınıflandırıcısı için ZOR OLUMSUZ örnek toplar (hard negative mining).

Mevcut model sistemdeki gibi (COCO araç tespiti + araç kümeleri, ~8 kare/sn) gezdirilir; kaza
olmayan yer ve zamanda "kaza" dediği bölgelerin hareket görüntüleri "normal" olarak kaydedilir:
  - ACCIDENT EĞİTİM bölümü: çarpışmadan 1,5 sn'den önce her yer; sonrasında çarpışma bölgesiyle
    kesişmeyen bölgeler (çarpışmadan hemen önceki yaklaşma belirsiz olduğu için alınmaz)
  - Pexels eğitim videoları (videolar/*.mp4, kazasız; sahne modeli eğitiminde kullanılan)
Doğrulama/test bölümlerine ve MOBESE test videolarına dokunulmaz.

  python egitim/kaza_zor_olumsuz.py --model modeller/kaza.pt --cikti veri/kaza/cls3/train/normal
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import random
import sys
import tempfile
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egitim.kaza_veri_hazirla import bolum, kesisir  # noqa: E402
from ihlal.kavga import bolge_kutusu  # noqa: E402
from ihlal.kaza_siniflandirici import BOLGE_KAT, KazaSinifAyarlari, KazaSiniflandirici  # noqa: E402


def gez(tespit, sinif, yol, adim, en_uzun, uygun, kaydet, esik):
    """uygun(t, bolge) True ise ve olasılık >= esik ise girdi kaydedilir. Kaydedilen sayısını döndürür."""
    sinif.sahne_degisti()
    c = cv2.VideoCapture(yol)
    son_t, n = -1.0, 0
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
        r = tespit.predict(f, classes=[2, 3, 5, 7], conf=0.25, imgsz=960, verbose=False, half=True)[0]
        sinif.son_girdiler = []
        sinif.guncelle(t, f, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
        olas = dict((tuple(k), p) for k, p in sinif._son_ham)
        for bolge, girdi in sinif.son_girdiler:
            if olas.get(tuple(bolge), 0) >= esik and uygun(t, bolge):
                kaydet(girdi, t)
                n += 1
    c.release()
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--zip", default="veri/accident.zip")
    p.add_argument("--cikti", required=True)
    p.add_argument("--esik", type=float, default=0.4)
    p.add_argument("--adim", type=float, default=0.24)
    p.add_argument("--sinir", type=int, default=600, help="ACCIDENT eğitim bölümünden rastgele bu kadar video")
    p.add_argument("--video-basina", type=int, default=12, help="bir videodan en fazla bu kadar örnek")
    a = p.parse_args()
    from ultralytics import YOLO
    tespit = YOLO("yolo26s.pt")
    sinif = KazaSiniflandirici(a.model, ayarlar=KazaSinifAyarlari(pencere=1, esik=2.0))
    sinif.girdi_sakla = True
    os.makedirs(a.cikti, exist_ok=True)
    random.seed(0)
    toplam = 0

    def kaydedici(onek):
        sayac = [0]

        def kaydet(girdi, t):
            if sayac[0] >= a.video_basina:
                return
            cv2.imwrite(os.path.join(a.cikti, f"zor_{onek}_{t:.2f}_{sayac[0]}.jpg"), girdi, [cv2.IMWRITE_JPEG_QUALITY, 90])
            sayac[0] += 1
        return kaydet

    # 1) Pexels eğitim videoları (kazasız)
    for v in sorted(glob.glob("videolar/*.mp4")):
        ad = os.path.splitext(os.path.basename(v))[0]
        n = gez(tespit, sinif, v, a.adim, 60.0, lambda t, b: True, kaydedici("pex_" + ad), a.esik)
        toplam += min(n, a.video_basina)
        print("pexels", ad, n, flush=True)

    # 2) ACCIDENT eğitim bölümü
    z = zipfile.ZipFile(a.zip)
    satirlar = [s for s in csv.DictReader(io.TextIOWrapper(z.open("metadata-real.csv"), encoding="utf-8"))
                if bolum(os.path.basename(s["path"])) == "train"]
    satirlar = random.sample(satirlar, min(a.sinir, len(satirlar)))
    gecici = tempfile.mkdtemp(prefix="kazazor_")
    for i, s in enumerate(satirlar):
        yol = os.path.join(gecici, "v.mp4")
        with z.open(s["path"]) as k, open(yol, "wb") as hedef:
            while parca := k.read(1 << 22):
                hedef.write(parca)
        c = cv2.VideoCapture(yol)
        w, h = c.get(cv2.CAP_PROP_FRAME_WIDTH), c.get(cv2.CAP_PROP_FRAME_HEIGHT)
        c.release()
        o = min(1.0, 1920 / max(w, h))
        w, h = int(w * o), int(h * o)
        ta = float(s["accident_time"])
        kutu = np.array([[float(s["x1"]) * w, float(s["y1"]) * h, float(s["x2"]) * w, float(s["y2"]) * h]])
        kaza_bolge = bolge_kutusu(kutu, BOLGE_KAT, h, w)
        uygun = lambda t, b: t < ta - 1.5 or not kesisir(b, kaza_bolge)   # noqa: E731
        kok = os.path.splitext(os.path.basename(s["path"]))[0]
        n = gez(tespit, sinif, yol, a.adim, 120.0, uygun, kaydedici("acc_" + kok), a.esik)
        os.remove(yol)
        toplam += min(n, a.video_basina)
        if i % 50 == 0:
            print(i, len(satirlar), "toplam", toplam, flush=True)
    print("bitti, zor olumsuz:", toplam)


if __name__ == "__main__":
    main()
