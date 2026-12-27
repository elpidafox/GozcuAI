"""
Kavga GÖRÜNÜM sınıflandırıcısı için veri: tek kareler (hareket değil, duruş/temas görüntüsü).

Kaynak: Hugging Face farazv2/violence-detection-violence-class (MIT etiketli; RLVS, SCVD, UCF-Crime,
spor görüntüleri gibi kaynaklardan derlenmiş kareler). Dosya adı "<Sinif>_<video>_<kare>.jpg".
  kavga  : Violence, Fighting, Assault
  normal : NonViolence, Normal
  (silahlı saldırı, ateş etme, vandalizm kavga sayılmaz, alınmaz)
Spor görüntüleri (Sports_NonFight) zor olumsuz örnektir: temas ve hızlı hareket var ama kavga yok.

Bölme video kimliğine göre yapılır (aynı videonun kareleri aynı bölümde):
  python egitim/kavga_gorunum_hazirla.py --kaynak veri/kavga/faraz --cikti veri/kavga/cls_gorunum
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import re

import cv2

KAVGA = {"Violence", "Fighting", "Assault"}
NORMAL = {"NonViolence", "Normal"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kaynak", required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--boyut", type=int, default=320)
    a = p.parse_args()
    say = {}
    for f in glob.glob(os.path.join(a.kaynak, "**", "*.jpg"), recursive=True):
        ad = os.path.splitext(os.path.basename(f))[0]
        sinif_ad = ad.split("_")[0]
        if sinif_ad in KAVGA:
            sinif = "kavga"
        elif sinif_ad in NORMAL:
            sinif = "normal"
        else:
            continue
        alt = os.path.relpath(f, a.kaynak).split(os.sep)[0]
        video = re.sub(r"_\d+$", "", ad)          # son kare numarası atılır
        h = int(hashlib.md5(f"{alt}/{video}".encode()).hexdigest(), 16) % 10
        bolum = "test" if h == 0 else "val" if h == 1 else "train"
        hedef = os.path.join(a.cikti, bolum, sinif)
        os.makedirs(hedef, exist_ok=True)
        img = cv2.imread(f)
        if img is None:
            continue
        o = a.boyut / max(img.shape[:2])
        if o < 1:
            img = cv2.resize(img, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(hedef, f"{alt}_{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        say[(bolum, sinif, alt)] = say.get((bolum, sinif, alt), 0) + 1
    for k in sorted(say):
        print(k, say[k])


if __name__ == "__main__":
    main()
