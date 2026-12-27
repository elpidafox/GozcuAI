"""
Kavga: hareket modeli + görünüm modeli birleşimini ölçmek için her bölgenin her turdaki iki
olasılığını kaydeder; eşik/ağırlık seçimi kayıttan yapılır (videolar bir kez işlenir).

  python egitim/kavga_birlesim_olc.py kayit --bolum val --cikti egitim_kosulari/kavga_val.json
  python egitim/kavga_birlesim_olc.py kayit --trafik --cikti egitim_kosulari/kavga_trafik.json
  python egitim/kavga_birlesim_olc.py ara --kayit egitim_kosulari/kavga_val.json egitim_kosulari/kavga_trafik.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def kayit(a):
    from ultralytics import YOLO

    from egitim.kavga_veri_hazirla import bolum, gruplari_oku
    from ihlal.kavga import KavgaDenetimi
    tespit = YOLO("yolo26s.pt")
    videolar = []
    if a.rwf:
        # RWF-2000 doğrulama bölümü: <kök>/val/Fight, <kök>/val/NonFight; her sınıftan rastgele a.sayi video
        import random
        random.seed(0)
        for sinif, gercek in (("Val_Fight", True), ("Val_NonFight", False)):
            liste = sorted(glob.glob(os.path.join(a.rwf, "**", "val", sinif, "*.avi"), recursive=True))
            videolar += [(v, gercek) for v in random.sample(liste, min(a.sayi, len(liste)))]
    elif a.trafik:
        videolar = [(v, False) for v in sorted(glob.glob("videolar/mobese/*"))]
    else:
        gruplar = gruplari_oku("veri/kavga/surv/videos.txt")
        sonraki = max(gruplar.values(), default=-1) + 1
        for v in sorted(glob.glob("veri/kavga/surv/**/*.mp4", recursive=True)):
            ad = os.path.splitext(os.path.basename(v))[0]
            if ad not in gruplar:
                gruplar[ad] = sonraki
                sonraki += 1
            if bolum(gruplar[ad]) == a.bolum:
                videolar.append((v, "/fight/" in v.replace("\\", "/")))
    sonuc = []
    for v, gercek in videolar:
        from ihlal.kavga import KavgaAyarlari
        ayar = KavgaAyarlari(**{x.split("=")[0]: type(getattr(KavgaAyarlari, x.split("=")[0]))(x.split("=")[1])
                                for x in a.ayar})
        k = KavgaDenetimi(a.model, gorunum_yolu=a.gorunum, ayarlar=ayar)
        k.kayit = []
        c = cv2.VideoCapture(v)
        son_t = -1.0
        while True:
            ok, f = c.read()
            if not ok:
                break
            t = c.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t > a.en_uzun:
                break
            if t - son_t >= a.adim - 1e-3:
                son_t = t
                f, _, kisiler, guvenler, araclar = k.kisileri_bul(tespit, f)
                k.guncelle(t, f, kisiler, guvenler, araclar)
        bolge_no = {}
        sonuc.append({"video": v, "kavga": gercek,
                      "kayit": [(t, bolge_no.setdefault(b, len(bolge_no)), ph, pg, s) for t, b, ph, pg, s in k.kayit]})
        print(os.path.basename(v), gercek, len(k.kayit), flush=True)
    json.dump(sonuc, open(a.cikti, "w"))


def olaylar(video, w, esik, pencere=4, suzgec=True):
    son: dict[int, list] = {}
    for t, b, ph, pg, s in video["kayit"]:
        p = 0.0 if (s and suzgec) else (1 - w) * ph + w * pg
        son.setdefault(b, []).append(p)
        x = son[b][-pencere:]
        if len(x) == pencere and sum(x) / pencere >= esik:
            return True
    return False


def ara(a):
    veriler = [v for f in a.kayit for v in json.load(open(f))]
    kavga = [v for v in veriler if v["kavga"]]
    normal = [v for v in veriler if not v["kavga"] and "mobese" not in v["video"]]
    trafik = [v for v in veriler if "mobese" in v["video"]]
    print(f"{len(kavga)} kavga, {len(normal)} normal, {len(trafik)} trafik videosu")
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        for esik in (0.5, 0.6, 0.7, 0.8, 0.9):
            dp = sum(olaylar(v, w, esik) for v in kavga)
            yp = sum(olaylar(v, w, esik) for v in normal)
            tr = sum(olaylar(v, w, esik) for v in trafik)
            print(f"w={w:.2f} esik={esik:.1f}: duyarlilik={dp / max(len(kavga), 1):.2f} "
                  f"normalde_alarm={yp}/{len(normal)} trafikte_alarm={tr}/{len(trafik)} "
                  f"dogruluk={(dp + len(normal) - yp) / max(len(kavga) + len(normal), 1):.3f}")


def main():
    p = argparse.ArgumentParser()
    alt = p.add_subparsers(dest="komut", required=True)
    k = alt.add_parser("kayit")
    k.add_argument("--bolum", default="val")
    k.add_argument("--trafik", action="store_true")
    k.add_argument("--rwf", default=None, help="RWF-2000 kök klasörü")
    k.add_argument("--sayi", type=int, default=50)
    k.add_argument("--model", default="modeller/kavga.pt", help="hareket modeli")
    k.add_argument("--ayar", nargs="*", default=[], help="KavgaAyarlari alanı=değer (ör. min_kisi_orani=0.05)")
    k.add_argument("--gorunum", default="runs/classify/egitim_kosulari/kavga_gorunum/weights/best.pt")
    k.add_argument("--adim", type=float, default=0.12, help="sn; sistem ~8 FPS işler")
    k.add_argument("--en-uzun", type=float, default=90.0)
    k.add_argument("--cikti", required=True)
    r = alt.add_parser("ara")
    r.add_argument("--kayit", nargs="+", required=True)
    a = p.parse_args()
    kayit(a) if a.komut == "kayit" else ara(a)


if __name__ == "__main__":
    main()
