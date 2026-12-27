"""
DENEY: tam kare kaza sınıflandırıcısını video düzeyinde ölçer (egitim/kaza_sahne_hazirla.py).
Her 0,16 sn'de olasılık kaydedilir; eşik/pencere kayıttan seçilir.

  python egitim/kaza_sahne_olc.py kayit --model M --bolum val --sinir 150 --cikti egitim_kosulari/sahne_val.json
  python egitim/kaza_sahne_olc.py kayit --model M --trafik --cikti egitim_kosulari/sahne_trafik.json
  python egitim/kaza_sahne_olc.py ara --kayit egitim_kosulari/sahne_val.json egitim_kosulari/sahne_trafik.json
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import sys
import tempfile
import zipfile
from collections import deque

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egitim.kaza_sahne_hazirla import ARALIK, BOYUT  # noqa: E402
from egitim.kaza_sinif_olc import BELIRSIZ, GERCEK_KAZALAR  # noqa: E402

ADIM = 0.16


def video_olasiliklari(model, yol, en_uzun=120.0):
    no = next(k for k, v in model.names.items() if v == "kaza")
    c = cv2.VideoCapture(yol)
    kareler, sonuc, son_t = deque(maxlen=64), [], -1.0
    while True:
        ok, f = c.read()
        if not ok:
            break
        t = c.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t > en_uzun:
            break
        kareler.append((t, cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (BOYUT, BOYUT),
                                      interpolation=cv2.INTER_AREA)))
        if t - son_t < ADIM - 1e-3 or t < 2 * ARALIK:
            continue
        son_t = t
        g = [min(kareler, key=lambda k: abs(k[0] - (t - j * ARALIK)))[1] for j in (2, 1, 0)]
        r = model.predict(cv2.merge(g), imgsz=BOYUT, verbose=False, half=True)[0]
        sonuc.append((t, float(r.probs.data[no])))
    c.release()
    return sonuc


def kayit(a):
    from ultralytics import YOLO

    from egitim.kaza_veri_hazirla import bolum
    m = YOLO(a.model)
    out = []
    if a.trafik:
        for v in sorted(glob.glob("videolar/mobese/*")):
            ad = os.path.splitext(os.path.basename(v))[0]
            out.append({"video": ad, "kaza_t": GERCEK_KAZALAR.get(ad), "acc": False, "p": video_olasiliklari(m, v)})
            print(ad, flush=True)
    else:
        z = zipfile.ZipFile(a.zip)
        satirlar = [s for s in csv.DictReader(io.TextIOWrapper(z.open("metadata-real.csv"), encoding="utf-8"))
                    if bolum(os.path.basename(s["path"])) == a.bolum]
        if a.sinir:
            satirlar = satirlar[:a.sinir]
        gecici = tempfile.mkdtemp(prefix="sahneolc_")
        for s in satirlar:
            yol = os.path.join(gecici, "v.mp4")
            with z.open(s["path"]) as k, open(yol, "wb") as h:
                while parca := k.read(1 << 22):
                    h.write(parca)
            out.append({"video": s["path"], "kaza_t": float(s["accident_time"]), "acc": True,
                        "p": video_olasiliklari(m, yol)})
            os.remove(yol)
            print(s["path"], flush=True)
    json.dump(out, open(a.cikti, "w"))


def alarmlar(p, esik, pencere, tekrar=10.0):
    al, son = [], []
    for t, x in p:
        son = (son + [x])[-pencere:]
        if len(son) == pencere and sum(son) / pencere >= esik and not any(t - t0 < tekrar for t0 in al):
            al.append(t)
    return al


def ara(a):
    V = [v for f in a.kayit for v in json.load(open(f))]
    acc = [v for v in V if v["acc"]]
    tr = [v for v in V if not v["acc"] and v["video"] not in BELIRSIZ]
    sure = sum(v["p"][-1][0] for v in tr if v["p"]) / 60
    print(f"{len(acc)} ACCIDENT, {len(tr)} trafik videosu ({sure:.1f} dk)")
    for pencere in (1, 2, 4, 6):
        for esik in (0.5, 0.7, 0.8, 0.9, 0.95):
            b = once = 0
            for v in acc:
                al = alarmlar(v["p"], esik, pencere, tekrar=0.0)
                b += any(v["kaza_t"] - 0.5 <= t <= v["kaza_t"] + 4 for t in al)
                once += len(alarmlar([x for x in v["p"] if x[0] < v["kaza_t"] - 0.5], esik, pencere))
            y = sum(len([t for t in alarmlar(v["p"], esik, pencere)
                         if v["kaza_t"] is None or not v["kaza_t"] - 1 <= t <= v["kaza_t"] + 5]) for v in tr)
            print(f"pencere={pencere} esik={esik:.2f}: bulunan={b}/{len(acc)} kazadan_once={once} trafik_yanlis={y}")


def main():
    p = argparse.ArgumentParser()
    alt = p.add_subparsers(dest="komut", required=True)
    k = alt.add_parser("kayit")
    k.add_argument("--zip", default="veri/accident.zip")
    k.add_argument("--model", required=True)
    k.add_argument("--bolum", default="val")
    k.add_argument("--sinir", type=int, default=0)
    k.add_argument("--trafik", action="store_true")
    k.add_argument("--cikti", required=True)
    r = alt.add_parser("ara")
    r.add_argument("--kayit", nargs="+", required=True)
    a = p.parse_args()
    kayit(a) if a.komut == "kayit" else ara(a)


if __name__ == "__main__":
    main()
