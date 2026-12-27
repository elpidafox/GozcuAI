"""
Roboflow "COCO Segmentation" dışa aktarımını YOLO segmentasyon düzenine çevirir.

Roboflow bazı projelerde YOLO segmentasyon biçimi sunmuyor; COCO çokgenleri
YOLO etiketine (sınıf x1 y1 x2 y2 ..., 0-1 aralığında) dönüştürülür. Tüm
kategoriler tek sınıfa eşlenir (ör. yaya_gecidi).

Kullanım:
    python egitim/coco_cevir.py --kaynak veri/yaya_gecidi_coco --cikti veri/yaya_gecidi --sinif yaya_gecidi
Çıktı: <cikti>/data.yaml, <cikti>/{train,valid}/{images,labels}
"""

import argparse
import json
import os
import shutil

import yaml


def bolumu_cevir(kaynak: str, cikti: str) -> tuple[int, int]:
    with open(os.path.join(kaynak, "_annotations.coco.json"), encoding="utf-8") as f:
        veri = json.load(f)
    goruntuler = {g["id"]: g for g in veri["images"]}
    satirlar: dict[int, list[str]] = {gid: [] for gid in goruntuler}
    for a in veri["annotations"]:
        g = goruntuler[a["image_id"]]
        w, h = g["width"], g["height"]
        for cokgen in a.get("segmentation") or []:
            if not isinstance(cokgen, list) or len(cokgen) < 6:   # RLE ya da 3 noktadan az
                continue
            nok = [min(max(v / (w if i % 2 == 0 else h), 0.0), 1.0) for i, v in enumerate(cokgen)]
            satirlar[a["image_id"]].append("0 " + " ".join(f"{v:.6f}" for v in nok))

    os.makedirs(os.path.join(cikti, "images"), exist_ok=True)
    os.makedirs(os.path.join(cikti, "labels"), exist_ok=True)
    for gid, g in goruntuler.items():
        ad = g["file_name"]
        shutil.copy(os.path.join(kaynak, ad), os.path.join(cikti, "images", ad))
        with open(os.path.join(cikti, "labels", os.path.splitext(ad)[0] + ".txt"), "w") as f:
            f.write("\n".join(satirlar[gid]))
    return len(goruntuler), sum(len(s) for s in satirlar.values())


def main():
    p = argparse.ArgumentParser(description="COCO segmentasyon -> YOLO segmentasyon")
    p.add_argument("--kaynak", required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--sinif", required=True, help="Tek sınıfın adı (ör. yaya_gecidi)")
    a = p.parse_args()

    bolumler = {}
    for b in ("train", "valid", "test"):
        if os.path.isfile(os.path.join(a.kaynak, b, "_annotations.coco.json")):
            n, k = bolumu_cevir(os.path.join(a.kaynak, b), os.path.join(a.cikti, b))
            bolumler[b] = f"{b}/images"
            print(f"[*] {b}: {n} görüntü, {k} çokgen")
    yaml_veri = {"path": os.path.abspath(a.cikti), "train": bolumler["train"],
                 "val": bolumler.get("valid", bolumler["train"]), "names": {0: a.sinif}}
    with open(os.path.join(a.cikti, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_veri, f, allow_unicode=True)
    print(f"[*] {os.path.join(a.cikti, 'data.yaml')}")


if __name__ == "__main__":
    main()
