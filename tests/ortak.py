"""Testlerin ortak yardımcıları: örnek analiz klasörü."""

import csv
import os

import numpy as np

from ihlal.goruntu import yaz
from ihlal.rapor import rapor_yaz, sonuc_json_yaz

BASLIK = ["ihlal", "kaynak", "arac_id", "arac_sinifi", "kare", "zaman_s",
          "x1", "y1", "x2", "y2", "kanit_goruntusu", "plaka"]
KAZA = ["kaza", "siniflandirici", 0, "arac", "k1", "4.00", 10, 10, 50, 50, "kaza_1.jpg", ""]
ISIK = ["kirmizi_isik", "isik", 7, "arac", "k2", "12.40", 50, 60, 150, 140, "isik_1.jpg", "34ABC123"]


def analiz_kur(klasor, satirlar, **secenek) -> str:
    """ihlaller.csv, kanıt kareleri ve sonuc.json."""
    k = str(klasor)
    os.makedirs(os.path.join(k, "kanit"), exist_ok=True)
    with open(os.path.join(k, "ihlaller.csv"), "w", newline="", encoding="utf-8-sig") as f:
        y = csv.writer(f)
        y.writerow(BASLIK)
        y.writerows(satirlar)
    for s in satirlar:
        yaz(os.path.join(k, "kanit", s[10]), np.zeros((200, 300, 3), np.uint8))
    sonuc_json_yaz(k, **{"video": "v.mp4", "sure_s": 60, "kamera": "sabit", "islem_s": 30,
                         "turler": sorted({s[0] for s in satirlar}), **secenek})
    return k


def rapor_metni(klasor) -> str:
    with open(rapor_yaz(str(klasor)), encoding="utf-8") as f:
        return f.read()
