"""
Kavga sınıflandırıcısını VİDEO düzeyinde ölçer: test bölümündeki her videoda kavga olayı çıkıyor mu?

Sistemdeki karar kuralı kullanılır (ihlal/kavga.py KavgaSiniflandirici): hareket görüntülerinin
kavga olasılığı kayan pencerede ortalanır; ortalama eşiği geçerse olay.

  python egitim/kavga_cls_olc.py --model <best.pt> --klasor veri/kavga/surv --gruplar veri/kavga/surv/videos.txt
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egitim.kavga_veri_hazirla import bolum, gruplari_oku  # noqa: E402


def video_olasiliklari(model, v: str, aralik_s=0.16, ornek_s=0.12, boyut=320):
    c = cv2.VideoCapture(v)
    fps = c.get(cv2.CAP_PROP_FPS) or 25.0
    gri = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        h, w = f.shape[:2]
        o = boyut / max(h, w)
        gri.append(cv2.cvtColor(cv2.resize(f, (int(w * o), int(h * o)), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY))
    d = max(1, round(aralik_s * fps))
    adim = max(1, round(ornek_s * fps))
    goruntuler = [cv2.merge([gri[i - d], gri[i], gri[i + d]]) for i in range(d, len(gri) - d, adim)]
    if not goruntuler:
        return []
    kavga_no = [k for k, v_ in model.names.items() if v_ == "kavga"][0]
    sonuc = model.predict(goruntuler, imgsz=256, verbose=False, half=True)
    return [float(r.probs.data[kavga_no]) for r in sonuc]


def karar(olasiliklar, esik: float, pencere: int) -> bool:
    for i in range(0, max(1, len(olasiliklar) - pencere + 1)):
        p = olasiliklar[i:i + pencere]
        if p and sum(p) / len(p) >= esik:
            return True
    return False


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--model", required=True)
    pa.add_argument("--klasor", required=True)
    pa.add_argument("--gruplar", default=None)
    pa.add_argument("--bolum", default="test")
    a = pa.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    gruplar = gruplari_oku(a.gruplar)
    sonraki = max(gruplar.values(), default=-1) + 1
    kayit = []
    for v in sorted(glob.glob(os.path.join(a.klasor, "**", "*.mp4"), recursive=True)):
        ad = os.path.splitext(os.path.basename(v))[0]
        if ad not in gruplar:
            gruplar[ad] = sonraki
            sonraki += 1
        if bolum(gruplar[ad]) != a.bolum:
            continue
        yol = v.replace("\\", "/")
        gercek = "/fight/" in yol or "/violent/" in yol
        kayit.append((ad, gercek, video_olasiliklari(model, v)))
    print(f"{len(kayit)} video ({sum(k[1] for k in kayit)} kavga)")
    for pencere in (4, 8):
        for esik in (0.5, 0.6, 0.7, 0.8, 0.9):
            dp = sum(1 for _, g, p in kayit if g and karar(p, esik, pencere))
            yp = sum(1 for _, g, p in kayit if not g and karar(p, esik, pencere))
            n_k = sum(1 for k in kayit if k[1])
            n_n = len(kayit) - n_k
            kes = dp / max(dp + yp, 1)
            duy = dp / max(n_k, 1)
            print(f"pencere={pencere} esik={esik:.1f}  kesinlik={kes:.3f} duyarlilik={duy:.3f} "
                  f"yanlis_alarm={yp}/{n_n} dogruluk={(dp + n_n - yp) / len(kayit):.3f}")


if __name__ == "__main__":
    main()
