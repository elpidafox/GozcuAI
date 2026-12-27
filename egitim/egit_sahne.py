"""
Sahne segmentasyon modelini eğitir (yol, emniyet şeridi, refüj, yaya geçidi).

Veri: Roboflow'dan "YOLOv11" / "YOLOv8" SEGMENTATION formatında dışa aktarılmış
klasör (içinde data.yaml olan). Sınıf adları ihlal/sahne.py'deki SAHNE_SINIFLARI adlarıyla
AYNI olmalı; farklı yazılan sınıflar ihlal kurallarına bağlanmaz.

Kullanım:
    python egitim/egit_sahne.py --veri veri/roboflow_sahne/data.yaml
    python egitim/egit_sahne.py --veri veri/roboflow_sahne/data.yaml --model yolo26m-seg.pt --epoch 150

Çıktı: modeller/sahne.pt  (calistir.py --sahne-modeli modeller/sahne.pt)
"""

import argparse
import os
import shutil
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ihlal.sahne import SAHNE_KURALLARI, SAHNE_SINIFLARI   # noqa: E402

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def siniflari_denetle(veri_yaml: str):
    with open(veri_yaml, encoding="utf-8") as f:
        veri = yaml.safe_load(f)
    adlar = veri.get("names")
    adlar = list(adlar.values()) if isinstance(adlar, dict) else list(adlar or [])
    bilinmeyen = [a for a in adlar if a not in SAHNE_SINIFLARI]
    print(f"[*] Veri setindeki sınıflar: {adlar}")
    if bilinmeyen:
        print(f"[UYARI] Rehberde olmayan sınıf adları: {bilinmeyen}. "
              f"Beklenen: {list(SAHNE_SINIFLARI)}")
    kurala_bagli = [a for a in adlar if a in SAHNE_KURALLARI]
    if not kurala_bagli:
        print("[UYARI] Hiçbir sınıf bir ihlal kuralına bağlı değil "
              f"({list(SAHNE_KURALLARI)}); model ihlal üretmeyecek.")


def main():
    p = argparse.ArgumentParser(description="Sahne segmentasyon modeli eğitimi")
    p.add_argument("--veri", required=True, help="data.yaml yolu")
    p.add_argument("--model", default="yolo26s-seg.pt", help="Başlangıç ağırlıkları (YOLO26)")
    p.add_argument("--epoch", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=-1, help="-1: GPU belleğine göre otomatik")
    p.add_argument("--cihaz", default="0")
    p.add_argument("--ad", default="sahne")
    a = p.parse_args()

    siniflari_denetle(a.veri)
    from ultralytics import YOLO
    model = YOLO(a.model)
    model.train(
        data=a.veri, epochs=a.epoch, imgsz=a.imgsz, batch=a.batch, device=a.cihaz,
        project=os.path.join(KOK, "egitim_kosulari"), name=a.ad, exist_ok=True,
        # Drone her yöne dönebilir ve her yükseklikten bakabilir
        degrees=180.0, flipud=0.5, fliplr=0.5, scale=0.5,
        # Hava/ışık çeşitliliği
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        patience=30, plots=True,
    )
    en_iyi = os.path.join(KOK, "egitim_kosulari", a.ad, "weights", "best.pt")
    hedef = os.path.join(KOK, "modeller", f"{a.ad}.pt")
    os.makedirs(os.path.dirname(hedef), exist_ok=True)
    shutil.copy(en_iyi, hedef)
    print(f"[*] Model kaydedildi: {hedef}")


if __name__ == "__main__":
    main()
