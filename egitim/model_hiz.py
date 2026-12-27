"""
Modellerin tek başına çıkarım süresi (RTX 4060 Laptop, FP16, sistemdeki girdi boyutlarıyla).
Gerçek bir video karesi kullanılır; 20 ısınma + 200 ölçüm, ortanca ve %95'lik süre yazılır.

  python egitim/model_hiz.py --kare videolar/mobese/montreal_pieix.webm
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import torch


def olc(ad, fn, n=200, isinma=20):
    for _ in range(isinma):
        fn()
    torch.cuda.synchronize()
    s = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        s.append((time.perf_counter() - t) * 1000)
    print(f"{ad}: ortanca {np.median(s):.1f} ms, %95 {np.percentile(s, 95):.1f} ms", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kare", required=True, help="kare alınacak video")
    a = p.parse_args()
    from ultralytics import YOLO
    c = cv2.VideoCapture(a.kare)
    c.set(cv2.CAP_PROP_POS_FRAMES, 300)
    _, f = c.read()
    k = cv2.resize(f, (256, 256))
    kw = dict(verbose=False, half=True, device="cuda")
    m = YOLO("modeller/arac_mobese.pt")
    olc("MOBESE araç/insan tespiti (YOLO26s, 1280)", lambda: m.predict(f, imgsz=1280, conf=0.25, **kw))
    co = YOLO("yolo26s.pt")
    olc("COCO araç tespiti (YOLO26s, 1280)", lambda: co.predict(f, imgsz=1280, conf=0.25, **kw))
    olc("COCO kişi/araç tespiti, kavga/kaza adayları (YOLO26s, 640)", lambda: co.predict(f, imgsz=640, conf=0.15, **kw))
    pl = YOLO("modeller/plaka.pt")
    olc("Plaka tespiti (YOLO26s, 640)", lambda: pl.predict(f[:640, :640], imgsz=640, **kw))
    for ad, yol in (("Kavga hareket", "modeller/kavga.pt"), ("Kavga görünüm", "modeller/kavga_gorunum.pt"),
                    ("Kaza bölge", "modeller/kaza.pt")):
        s = YOLO(yol)
        olc(f"{ad} sınıflandırıcısı (YOLO26s-cls, 256, 4 bölge)", lambda: s.predict([k] * 4, imgsz=256, **kw))
    d = YOLO("modeller/arac.pt")
    olc("Drone araç/insan tespiti (YOLO26s, 960 dilim)", lambda: d.predict(f[:960, :960], imgsz=960, **kw))
    print(f"en yüksek GPU belleği: {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
