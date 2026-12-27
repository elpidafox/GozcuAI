"""
MOBESE araç modeli için veri: UA-DETRAC (köprü üstü trafik kameraları) + VisDrone örneği.

- UA-DETRAC eğitim dizilerinin her N. karesi; "ignored" bölgeler griye boyanır (orada
  etiketsiz araçlar var, model onları arka plan diye öğrenmesin). Sınıf 0 = arac.
- İnsan sınıfı unutulmasın diye VisDrone_ikili eğitim görüntülerinden rastgele bir örnek.
- Doğrulama: UA-DETRAC test dizilerinin her M. karesi (yalnızca araç).

Kullanım:
    python egitim/ua_detrac_hazirla.py --egitim-zip veri/ua_detrac/train.zip --test-zip veri/ua_detrac/test.zip
Çıktı: veri/mobese_arac/{train,val}/{images,labels}, train.txt, data.yaml
"""

import argparse
import csv
import io
import os
import random
import zipfile
from collections import defaultdict

import cv2
import numpy as np
import yaml

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def diziyi_yaz(z, d, kareler, cikti, onek):
    gt, yok = defaultdict(list), defaultdict(list)
    boyut = {}
    for r in csv.DictReader(io.TextIOWrapper(z.open(f"{d}/annotations.csv"), encoding="utf-8")):
        k = [float(r[x]) for x in ("xmin", "ymin", "xmax", "ymax")]
        (gt if r["class"] == "vehicle" else yok)[r["filename"]].append(k)
        boyut[r["filename"]] = (int(r["width"]), int(r["height"]))
    n = 0
    for f in sorted(boyut)[::kareler]:
        img = cv2.imdecode(np.frombuffer(z.read(f"{d}/{f}"), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        for x1, y1, x2, y2 in yok[f]:
            img[int(y1):int(y2), int(x1):int(x2)] = 114
        ad = f"{onek}_{d}_{os.path.splitext(f)[0]}"
        cv2.imwrite(os.path.join(cikti, "images", ad + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(cikti, "labels", ad + ".txt"), "w") as fo:
            for x1, y1, x2, y2 in gt[f]:
                fo.write(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--egitim-zip", required=True)
    p.add_argument("--test-zip", required=True)
    p.add_argument("--cikti", default=os.path.join(KOK, "veri", "mobese_arac"))
    p.add_argument("--adim", type=int, default=10)
    p.add_argument("--val-adim", type=int, default=50)
    p.add_argument("--visdrone", default=os.path.join(os.path.expanduser("~"), "datasets", "VisDrone_ikili"))
    p.add_argument("--visdrone-sayi", type=int, default=2500)
    a = p.parse_args()

    for b in ("train", "val"):
        for d in ("images", "labels"):
            os.makedirs(os.path.join(a.cikti, b, d), exist_ok=True)
    toplam = {}
    for zip_yol, bolum, adim in ((a.egitim_zip, "train", a.adim), (a.test_zip, "val", a.val_adim)):
        z = zipfile.ZipFile(zip_yol)
        diziler = sorted({n.split("/")[0] for n in z.namelist() if n.endswith("annotations.csv")})
        toplam[bolum] = sum(diziyi_yaz(z, d, adim, os.path.join(a.cikti, bolum), "ud") for d in diziler)
        print(f"[*] {bolum}: {len(diziler)} dizi, {toplam[bolum]} kare", flush=True)

    # Eğitim listesi: UA-DETRAC + VisDrone örneği (insan sınıfı ve tepeden bakış unutulmasın)
    vd = os.path.join(a.visdrone, "images", "train")
    vd_resimler = sorted(os.listdir(vd)) if os.path.isdir(vd) else []
    random.seed(0)
    secilen = random.sample(vd_resimler, min(a.visdrone_sayi, len(vd_resimler)))
    tren = [os.path.join(a.cikti, "train", "images", f) for f in sorted(os.listdir(os.path.join(a.cikti, "train", "images")))]
    tren += [os.path.join(vd, f) for f in secilen]
    with open(os.path.join(a.cikti, "train.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(tren))
    yaml.safe_dump({"path": a.cikti, "train": "train.txt", "val": "val/images",
                    "names": {0: "arac", 1: "insan"}},
                   open(os.path.join(a.cikti, "data.yaml"), "w", encoding="utf-8"), allow_unicode=True)
    print(f"[*] eğitim listesi: {len(tren)} görüntü ({len(secilen)} VisDrone)")


if __name__ == "__main__":
    main()
