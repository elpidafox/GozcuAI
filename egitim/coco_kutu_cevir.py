"""
COCO kutu (bbox) etiketlerini YOLO tespit düzenine çevirir; tüm kategoriler tek sınıf.

Kullanım:
    python egitim/coco_kutu_cevir.py --kaynak veri/plaka_coco --cikti veri/plaka --sinif plaka
Kaynakta train/valid/test klasörleri ve her birinde _annotations.coco.json bulunur.
"""

import argparse
import json
import os
import shutil

import yaml


def bolumu_cevir(kaynak: str, cikti: str) -> int:
    with open(os.path.join(kaynak, "_annotations.coco.json"), encoding="utf-8") as f:
        veri = json.load(f)
    goruntuler = {g["id"]: g for g in veri["images"]}
    satirlar: dict[int, list[str]] = {gid: [] for gid in goruntuler}
    for a in veri["annotations"]:
        g = goruntuler[a["image_id"]]
        w, h = g["width"], g["height"]
        x, y, bw, bh = a["bbox"]
        if bw <= 1 or bh <= 1:
            continue
        satirlar[a["image_id"]].append(
            f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    for d in ("images", "labels"):
        os.makedirs(os.path.join(cikti, d), exist_ok=True)
    for gid, g in goruntuler.items():
        shutil.copy(os.path.join(kaynak, g["file_name"]), os.path.join(cikti, "images", g["file_name"]))
        with open(os.path.join(cikti, "labels", os.path.splitext(g["file_name"])[0] + ".txt"), "w") as f:
            f.write("\n".join(satirlar[gid]))
    return len(goruntuler)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kaynak", required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--sinif", required=True)
    a = p.parse_args()
    bolumler = [b for b in ("train", "valid", "test") if os.path.isdir(os.path.join(a.kaynak, b))]
    for b in bolumler:
        print(f"[*] {b}: {bolumu_cevir(os.path.join(a.kaynak, b), os.path.join(a.cikti, b))} görüntü")
    yaml.safe_dump({"path": os.path.abspath(a.cikti), "train": "train/images", "val": "valid/images",
                    "test": "test/images" if "test" in bolumler else None, "names": {0: a.sinif}},
                   open(os.path.join(a.cikti, "data.yaml"), "w", encoding="utf-8"), allow_unicode=True)


if __name__ == "__main__":
    main()
