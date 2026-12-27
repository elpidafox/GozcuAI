"""
Kavga tespitini SİSTEMDEKİ haliyle (kişi tespiti + yakın kişi bölgesi + sınıflandırıcı) test
videolarında ölçer: sistem ~8 FPS işlediği için her 3. kare kullanılır.

  python egitim/kavga_sistem_olc.py --model modeller/kavga.pt --klasor veri/kavga/surv
         --gruplar veri/kavga/surv/videos.txt --bolum test
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egitim.kavga_veri_hazirla import bolum, gruplari_oku  # noqa: E402
from ihlal.kavga import KavgaAyarlari, KavgaDenetimi  # noqa: E402


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--model", required=True)
    pa.add_argument("--klasor", required=True)
    pa.add_argument("--gruplar", default=None)
    pa.add_argument("--bolum", default="test")
    pa.add_argument("--atla", type=int, default=3)
    pa.add_argument("--ayar", nargs="*", default=[])
    a = pa.parse_args()
    from ultralytics import YOLO
    tespit = YOLO("yolo26s.pt")
    ayarlar = KavgaAyarlari()
    for s in a.ayar:
        ad, d = s.split("=")
        setattr(ayarlar, ad, type(getattr(ayarlar, ad))(float(d)))
    gruplar = gruplari_oku(a.gruplar)
    sonraki = max(gruplar.values(), default=-1) + 1
    dp = yp = n_k = n_n = 0
    yanlis = []
    for v in sorted(glob.glob(os.path.join(a.klasor, "**", "*.mp4"), recursive=True)):
        ad = os.path.splitext(os.path.basename(v))[0]
        if ad not in gruplar:
            gruplar[ad] = sonraki
            sonraki += 1
        if bolum(gruplar[ad]) != a.bolum:
            continue
        gercek = "/fight/" in v.replace("\\", "/")
        k = KavgaDenetimi(a.model, ayarlar=ayarlar)
        c = cv2.VideoCapture(v)
        fps = c.get(cv2.CAP_PROP_FPS) or 25.0
        n, olay = 0, []
        while True:
            ok, f = c.read()
            if not ok:
                break
            if n % a.atla == 0:
                r = tespit.predict(f, classes=[0, 1, 2, 3, 5, 7], conf=0.15, imgsz=640, verbose=False, half=True)[0]
                sinif = r.boxes.cls.cpu().numpy().astype(int)
                xyxy, gv = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
                insan = sinif == 0
                olay += k.guncelle(n / fps, f, xyxy[insan], gv[insan], xyxy[~insan & (gv >= 0.3)])
            n += 1
        bulundu = bool(olay)
        if gercek:
            n_k += 1
            dp += bulundu
            if not bulundu:
                yanlis.append(("kacti", ad))
        else:
            n_n += 1
            yp += bulundu
            if bulundu:
                yanlis.append(("yanlis_alarm", ad))
    kes = dp / max(dp + yp, 1)
    duy = dp / max(n_k, 1)
    print(f"{n_k + n_n} video ({n_k} kavga): kesinlik={kes:.3f} duyarlilik={duy:.3f} "
          f"yanlis_alarm={yp}/{n_n} dogruluk={(dp + n_n - yp) / max(n_k + n_n, 1):.3f}")
    print(" ".join(f"{t}:{v}" for t, v in yanlis))


if __name__ == "__main__":
    main()
