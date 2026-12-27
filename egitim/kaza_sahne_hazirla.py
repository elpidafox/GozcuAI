"""
DENEY: tam kare (sahne) kaza sınıflandırıcısı için veri.

Bölge sınıflandırıcısı (ihlal/kaza_siniflandirici.py) araç kümesi tespit edilemeyen kazaları hiç
göremiyor (doğrulama videolarının ~%16'sı). Bu deney, kümeye bağlı kalmadan tüm karenin hareket
görüntüsünü (t - 2d, t - d, t) sınıflar: "şu an sahnede çarpışma var mı?"
  kaza  : çarpışma anından sonraki 1,5 sn (ACCIDENT etiketi)
  normal: çarpışmadan en az 2 sn önce + Pexels kazasız trafik videoları (yalnızca eğitim)
Bölme video adına göre (kaza_veri_hazirla.bolum ile aynı).

  python egitim/kaza_sahne_hazirla.py --cikti veri/kaza/sahne
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import random
import sys
import tempfile
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egitim.kaza_veri_hazirla import bolum  # noqa: E402

ARALIK = 0.16
BOYUT = 384


def hareket_kareleri(yol: str, zamanlar: list[float]) -> dict[float, np.ndarray]:
    cap = cv2.VideoCapture(yol)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    gerek = {}
    for t in zamanlar:
        for k in (2, 1, 0):
            gerek.setdefault(int(round((t - k * ARALIK) * fps)), None)
    son, i, gri = max(gerek, default=-1), 0, {}
    while i <= son:
        ok, f = cap.read()
        if not ok:
            break
        if i in gerek:
            gri[i] = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)
        i += 1
    cap.release()
    sonuc = {}
    for t in zamanlar:
        k = [gri.get(int(round((t - j * ARALIK) * fps))) for j in (2, 1, 0)]
        if all(x is not None for x in k):
            sonuc[t] = cv2.merge(k)
    return sonuc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", default="veri/accident.zip")
    p.add_argument("--cikti", required=True)
    a = p.parse_args()
    random.seed(0)
    say = {}

    def kaydet(img, b, sinif, ad):
        d = os.path.join(a.cikti, b, sinif)
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, ad + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        say[(b, sinif)] = say.get((b, sinif), 0) + 1

    for v in sorted(glob.glob("videolar/*.mp4")):
        cap = cv2.VideoCapture(v)
        sure = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25.0)
        cap.release()
        aday = list(np.arange(0.5, max(sure - 0.1, 0.6), 0.5))
        zaman = sorted(random.sample(aday, min(40, len(aday))))
        kok = os.path.splitext(os.path.basename(v))[0]
        for t, img in hareket_kareleri(v, zaman).items():
            kaydet(img, "train", "normal", f"pex_{kok}_{t:.2f}")

    z = zipfile.ZipFile(a.zip)
    satirlar = list(csv.DictReader(io.TextIOWrapper(z.open("metadata-real.csv"), encoding="utf-8")))
    gecici = tempfile.mkdtemp(prefix="kazasahne_")
    for n, s in enumerate(satirlar):
        yol = os.path.join(gecici, "v.mp4")
        with z.open(s["path"]) as k, open(yol, "wb") as hedef:
            while parca := k.read(1 << 22):
                hedef.write(parca)
        ta, sure = float(s["accident_time"]), float(s["duration"] or 0)
        kaza = [t for t in np.arange(ta, ta + 1.5, 0.15) if t < sure - 0.05]
        once = list(np.arange(2 * ARALIK + 0.05, ta - 2.0, 0.3))
        once = random.sample(once, min(8, len(once)))
        kareler = hareket_kareleri(yol, kaza + once)
        os.remove(yol)
        b = bolum(os.path.basename(s["path"]))
        kok = os.path.splitext(os.path.basename(s["path"]))[0]
        for t, img in kareler.items():
            kaydet(img, b, "kaza" if t >= ta else "normal", f"{kok}_{t:.2f}")
        if n % 200 == 0:
            print(n, dict(sorted(say.items())), flush=True)
    print("bitti", dict(sorted(say.items())))


if __name__ == "__main__":
    main()
