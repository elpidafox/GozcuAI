"""
Kaza tespitinin koşullara göre başarısı (ACCIDENT üst verisi: kaza türü, gün zamanı, hava, yol tipi, görüntü kalitesi).

Kayıt dosyaları egitim/kaza_sinif_olc.py kayit çıktısıdır; karar sistemdeki varsayılan ayarlarla
(sınıflandırıcı: pencere, eşik, duruş doğrulaması; ve akan trafikte duran araç) kayıttan yeniden üretilir.

  python egitim/kaza_kosul_tablo.py --kayit egitim_kosulari/kaza_dusuk_val.json egitim_kosulari/kaza_dusuk_test.json
         --cikti cikti/kaza_kosul.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import zipfile
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egitim.kaza_sinif_olc import alarmlar, dogrula, kesisir, tekillestir  # noqa: E402
from egitim.kaza_duran_olc import duran_olaylari, genis, sinif_olaylari  # noqa: E402
from ihlal.kaza_duran import DuranAracAyarlari  # noqa: E402
from ihlal.kaza_siniflandirici import KazaSinifAyarlari  # noqa: E402

ALANLAR = {"type": "Kaza türü", "day_time": "Gün zamanı", "weather": "Hava", "scene_layout": "Yol tipi",
           "quality": "Görüntü kalitesi"}


def bulundu_mu(v, ay: KazaSinifAyarlari) -> bool:
    al = sinif_olaylari(v, ay)   # sistemdeki gibi: duruşla doğrulanan + çok emin alarmlar
    if any(v["kaza_t"] - 0.5 <= t <= v["kaza_t"] + 4 and kesisir(k, v["kaza_kutu"]) for t, k in al):
        return True
    # sistemdeki gibi: akan trafikte duran araç belirtisi de sayılır (ihlal/kaza_duran.py)
    return any(v["kaza_t"] - 1 <= t <= v["kaza_t"] + 6 and kesisir(k, genis(v["kaza_kutu"]))
               for t, k in duran_olaylari(v, DuranAracAyarlari()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kayit", nargs="+", required=True)
    p.add_argument("--zip", default="veri/accident.zip")
    p.add_argument("--cikti", default="")
    a = p.parse_args()
    z = zipfile.ZipFile(a.zip)
    meta = {s["path"]: s for s in csv.DictReader(io.TextIOWrapper(z.open("metadata-real.csv"), encoding="utf-8"))}
    ay = KazaSinifAyarlari()
    videolar = [v for f in a.kayit for v in json.load(open(f)) if v["kaza_kutu"]]
    sonuc = [(meta[v["video"]], bulundu_mu(v, ay)) for v in videolar]
    satirlar = [("Tümü", "", len(sonuc), sum(b for _, b in sonuc))]
    for alan, ad in ALANLAR.items():
        g = defaultdict(lambda: [0, 0])
        for m, b in sonuc:
            g[m[alan] or "?"][0] += 1
            g[m[alan] or "?"][1] += b
        for deger, (n, b) in sorted(g.items(), key=lambda x: -x[1][0]):
            satirlar.append((ad, deger, n, b))
    for ad, deger, n, b in satirlar:
        print(f"{ad:18s} {deger:22s} {b:4d}/{n:<4d} %{100 * b / n:5.1f}")
    if a.cikti:
        with open(a.cikti, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["alan", "deger", "video", "bulunan", "oran"])
            for ad, deger, n, b in satirlar:
                w.writerow([ad, deger, n, b, round(b / n, 3)])


if __name__ == "__main__":
    main()
