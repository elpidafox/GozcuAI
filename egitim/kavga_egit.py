"""
Kavga sınıflandırıcısını (YOLO26s-cls) hareket görüntüleriyle eğitir (bkz. kavga_veri_hazirla.py).

  python egitim/kavga_egit.py --veri veri/kavga/cls_surv --ad kavga_cls1
"""

import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True)
    p.add_argument("--ad", default="kavga_cls")
    p.add_argument("--epoch", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--temel", default="yolo26s-cls.pt", help="başlangıç modeli (ör. yolo26m-cls.pt)")
    p.add_argument("--renk", action="store_true",
                   help="renk büyütmesi açık (tek kare görünüm modeli; hareket görüntüsünde kapalı olmalı)")
    a = p.parse_args()
    from ultralytics import YOLO
    m = YOLO(a.temel)
    # Renk kanalları zamanı taşıdığı için renk büyütmesi kapalı (kanal sırası/tonu değişmemeli)
    renk = dict(hsv_h=0.015, hsv_s=0.5, hsv_v=0.4) if a.renk else dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.2)
    m.train(data=a.veri, epochs=a.epoch, imgsz=a.imgsz, batch=a.batch, project="egitim_kosulari", name=a.ad,
            exist_ok=True, workers=a.workers, patience=10, fliplr=0.5, plots=False, verbose=False, **renk)


if __name__ == "__main__":
    main()
