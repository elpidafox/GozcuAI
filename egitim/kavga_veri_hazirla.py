"""
Kavga sınıflandırıcısı (YOLO26s-cls) için hareket görüntüleri üretir.

Tek bir kare kavgayı göstermez; hareket gösterir. Bu yüzden her örnek, aynı videodan zaman
aralıklı üç gri karenin üç renk kanalına konmasıyla oluşur: (t - d, t, t + d). Hareketsiz
yerler gri kalır, hareket eden yerler renkli saçaklanır. Böylece hazır görüntü sınıflandırıcısı
hareketi "görür".

Bölme kaynak videoya göre yapılır: aynı YouTube videosundan kesilmiş klipler (aynı kamera, aynı
kişiler) eğitim ve teste birlikte düşerse model sahneyi ezberler ve başarı şişer. --gruplar ile
verilen videos.txt'deki her kaynak bir gruptur; listede olmayan klip kendi grubudur.
  grup sırası % 5 == 0 -> test, == 4 -> val, diğerleri -> train

  python egitim/kavga_veri_hazirla.py --klasor veri/kavga/surv --cikti veri/kavga/cls
"""

from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np


def hareket_goruntusu(gri_kareler: list[np.ndarray], i: int, d: int) -> np.ndarray | None:
    if i - d < 0 or i + d >= len(gri_kareler):
        return None
    return cv2.merge([gri_kareler[i - d], gri_kareler[i], gri_kareler[i + d]])


def bolum(no: int) -> str:
    return "test" if no % 5 == 0 else "val" if no % 5 == 4 else "train"


def gruplari_oku(yol: str | None) -> dict[str, int]:
    """videos.txt: kaynak URL satırı, ardından 'fi001: ...' satırları -> klip adı -> grup no."""
    grup, no = {}, -1
    if not yol:
        return grup
    for satir in open(yol, encoding="utf-8", errors="ignore"):
        satir = satir.strip()
        if satir.startswith("http"):
            no += 1
        elif ":" in satir and no >= 0:
            grup[satir.split(":")[0].strip()] = no
    return grup


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--klasor", required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--aralik_s", type=float, default=0.16, help="kanallar arası zaman farkı")
    p.add_argument("--ornek_s", type=float, default=0.12, help="örnekler arası zaman")
    p.add_argument("--boyut", type=int, default=320)
    p.add_argument("--gruplar", default=None, help="kaynak listesi (videos.txt)")
    p.add_argument("--kirp", action="store_true",
                   help="tam kare yerine sistemdeki gibi yakın kişi kümelerinin bölgesi (ihlal/kavga.py)")
    p.add_argument("--renkli", action="store_true",
                   help="--kirp ile: hareket görüntüsü yerine bölgenin renkli kesiti (görünüm modeli için)")
    p.add_argument("--rwf", action="store_true",
                   help="RWF-2000 (.avi, Fight/NonFight): kendi train bölümü train/val (YouTube kimliğine göre), "
                        "val bölümü test olur")
    a = p.parse_args()
    say = {}
    gruplar = gruplari_oku(a.gruplar)
    tespit = None
    if a.kirp:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from ultralytics import YOLO
        from ihlal.kavga import KavgaAyarlari, bolge_kutusu, kume_bul, maskeli_girdi
        tespit = YOLO("yolo26s.pt")
        ka = KavgaAyarlari()
    sonraki = max(gruplar.values(), default=-1) + 1
    uzanti = "*.avi" if a.rwf else "*.mp4"
    for v in sorted(glob.glob(os.path.join(a.klasor, "**", uzanti), recursive=True)):
        yol = v.replace("\\", "/")
        kucuk = yol.lower()
        sinif = "kavga" if any(k in kucuk for k in ("/fight/", "/violent/", "/train_fight/", "/val_fight/")) else "normal"
        ad = os.path.splitext(os.path.basename(v))[0]
        c = cv2.VideoCapture(v)
        fps = c.get(cv2.CAP_PROP_FPS) or 25.0
        gri = []
        tam = []   # --kirp: tam çözünürlüklü gri kareler
        while True:
            ok, f = c.read()
            if not ok:
                break
            if tespit is not None:
                tam.append((f, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
                continue
            h, w = f.shape[:2]
            o = a.boyut / max(h, w)
            gri.append(cv2.cvtColor(cv2.resize(f, (int(w * o), int(h * o)), interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2GRAY))
        d = max(1, round(a.aralik_s * fps))
        adim = max(1, round(a.ornek_s * fps))
        if a.rwf:
            # aynı YouTube videosundan klipler aynı bölüme düşsün
            import hashlib
            kaynak = ad.rsplit("_", 1)[0]
            b = "test" if "/val/" in kucuk else (
                "val" if int(hashlib.md5(kaynak.encode()).hexdigest(), 16) % 10 == 0 else "train")
            ad = "rwf_" + ad
        else:
            if ad not in gruplar:
                gruplar[ad] = sonraki
                sonraki += 1
            b = bolum(gruplar[ad])
        hedef = os.path.join(a.cikti, b, sinif)
        os.makedirs(hedef, exist_ok=True)
        if tespit is not None:
            # sistemdeki gibi: kanallar (t - 2d, t - d, t), bölge t anındaki yakın kişi kümesi
            for i in range(2 * d, len(tam), adim):
                f, g = tam[i]
                r = tespit.predict(f, classes=[0], conf=0.15, imgsz=640, verbose=False, half=True)[0]
                kut = r.boxes.xyxy.cpu().numpy()[r.boxes.conf.cpu().numpy() >= ka.min_kisi_guven]
                h, w = g.shape
                for j, k in enumerate(kume_bul(kut, ka.yakin_boy) if len(kut) >= 2 else []):
                    bx1, by1, bx2, by2 = bolge_kutusu(kut[k], ka.bolge_kat, h, w)
                    if bx2 - bx1 < 16:
                        continue
                    if a.renkli:
                        img = cv2.resize(f[by1:by2, bx1:bx2], (ka.boyut, ka.boyut), interpolation=cv2.INTER_AREA)
                    else:
                        img = maskeli_girdi((tam[i - 2 * d][1], tam[i - d][1], g), kut[k], (bx1, by1, bx2, by2),
                                            ka.boyut, ka.maske_pay)
                    cv2.imwrite(os.path.join(hedef, f"{ad}_{i:04d}_{j}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    say[(b, sinif)] = say.get((b, sinif), 0) + 1
            continue
        for i in range(d, len(gri) - d, adim):
            img = hareket_goruntusu(gri, i, d)
            cv2.imwrite(os.path.join(hedef, f"{ad}_{i:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            say[(b, sinif)] = say.get((b, sinif), 0) + 1
    for k in sorted(say):
        print(k, say[k])


if __name__ == "__main__":
    main()
