"""
Araç tespitini MOBESE açısında ölçer: UA-DETRAC test dizileri (köprü üstü trafik
kameraları, 960x540). Her dizinin her N. karesi alınır; "ignored" bölgelere düşen
tahminler sayılmaz. Tek sınıf (araç) için AP50 ve en iyi F1'deki kesinlik/duyarlılık.

Kullanım:
    python egitim/ua_detrac_degerlendir.py --zip veri/ua_detrac/test.zip --model modeller/arac.pt
    python egitim/ua_detrac_degerlendir.py --zip veri/ua_detrac/test.zip --model yolo26s.pt --coco
    python egitim/ua_detrac_degerlendir.py --zip veri/ua_detrac/test.zip --model modeller/arac_mobese.pt --ek-model yolo26s.pt
"""

import argparse
import csv
import io
import zipfile
from collections import defaultdict

import cv2
import numpy as np


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, :2], b[None, :, :2]).transpose(2, 0, 1)
    x2, y2 = np.minimum(a[:, None, 2:], b[None, :, 2:]).transpose(2, 0, 1)
    kesisim = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan = lambda k: (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])   # noqa: E731
    return kesisim / (alan(a)[:, None] + alan(b)[None, :] - kesisim + 1e-9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--coco", action="store_true", help="COCO modeli: car/motorcycle/bus/truck araç sayılır")
    p.add_argument("--ek-model", default=None,
                   help="COCO modeli; sonuçları --model ile birleştirilir (calistir.py --sabit'teki gibi)")
    p.add_argument("--adim", type=int, default=25)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.05)
    a = p.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.model)
    if a.coco:
        siniflar = [2, 3, 5, 7]   # car, motorcycle, bus, truck
    else:
        siniflar = [k for k, v in model.names.items() if v in ("arac", "car", "vehicle")]
    ek = YOLO(a.ek_model) if a.ek_model else None
    if ek is not None:
        import os
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from ihlal.birlesik import birlestir
    z = zipfile.ZipFile(a.zip)
    diziler = sorted({n.split("/")[0] for n in z.namelist() if n.endswith("annotations.csv")})

    tahminler, n_gt = [], 0   # (güven, doğru mu)
    for d in diziler:
        gt, yok = defaultdict(list), defaultdict(list)
        for r in csv.DictReader(io.TextIOWrapper(z.open(f"{d}/annotations.csv"), encoding="utf-8")):
            k = [float(r[x]) for x in ("xmin", "ymin", "xmax", "ymax")]
            (gt if r["class"] == "vehicle" else yok)[r["filename"]].append(k)
        kareler = sorted(gt)[:: a.adim]
        for f in kareler:
            img = cv2.imdecode(np.frombuffer(z.read(f"{d}/{f}"), np.uint8), cv2.IMREAD_COLOR)
            r = model.predict(img, classes=siniflar, conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
            if ek is not None:
                r2 = ek.predict(img, classes=[2, 3, 5, 7], conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
                r = birlestir([r, r2], [{k: "arac" for k in siniflar}, {k: "arac" for k in (2, 3, 5, 7)}])
            kut = r.boxes.xyxy.cpu().numpy()
            gv = r.boxes.conf.cpu().numpy()
            # Yok sayılan bölgelerin içine düşen tahminler değerlendirmeye girmez
            if yok[f] and len(kut):
                y = np.array(yok[f])
                m = (kut[:, :2] + kut[:, 2:]) / 2
                icinde = ((m[:, None, 0] >= y[None, :, 0]) & (m[:, None, 0] <= y[None, :, 2])
                          & (m[:, None, 1] >= y[None, :, 1]) & (m[:, None, 1] <= y[None, :, 3])).any(1)
                kut, gv = kut[~icinde], gv[~icinde]
            g = np.array(gt[f])
            n_gt += len(g)
            sira = np.argsort(-gv)
            kullanildi = np.zeros(len(g), bool)
            ious = iou(kut[sira], g) if len(kut) and len(g) else np.zeros((len(kut), 0))
            for i, j in enumerate(sira):
                eslesme = False
                if ious.shape[1]:
                    adaylar = np.where((ious[i] >= 0.5) & ~kullanildi)[0]
                    if len(adaylar):
                        kullanildi[adaylar[np.argmax(ious[i][adaylar])]] = True
                        eslesme = True
                tahminler.append((float(gv[j]), eslesme))
        print(f"  {d}: {len(kareler)} kare", flush=True)

    tahminler.sort(key=lambda x: -x[0])
    dogru = np.cumsum([t[1] for t in tahminler])
    kesinlik = dogru / np.arange(1, len(tahminler) + 1)
    duyarlilik = dogru / max(n_gt, 1)
    # COCO tarzı 101 noktalı interpolasyon
    ap = np.mean([kesinlik[duyarlilik >= r].max() if (duyarlilik >= r).any() else 0
                  for r in np.linspace(0, 1, 101)])
    f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik + 1e-9)
    i = int(np.argmax(f1))
    print(f"[*] {a.model}: {n_gt} araç, AP50 %{ap * 100:.1f}; en iyi F1 {f1[i]:.3f} "
          f"(kesinlik %{kesinlik[i] * 100:.1f}, duyarlılık %{duyarlilik[i] * 100:.1f}, güven {tahminler[i][0]:.2f})")


if __name__ == "__main__":
    main()
