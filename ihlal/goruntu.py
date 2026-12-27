"""
Görüntü dosyası yardımcıları.

Windows'ta cv2.imread / cv2.imwrite Türkçe karakter içeren yolları
(ör. "Masaüstü") açamaz. Bu yüzden dosya numpy ile okunup/yazılıp
OpenCV'ye bellekten verilir.
"""

import os
import re

import cv2
import numpy as np

GECERLI_UZANTILAR = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")


def dogal_sira(ad: str):
    """'2.jpg' < '10.jpg' sıralaması için anahtar."""
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", ad)]


def kareleri_listele(klasor: str) -> list[str]:
    """Klasördeki görüntü dosyalarını doğal sırayla döndürür."""
    kareler = [f for f in os.listdir(klasor) if f.lower().endswith(GECERLI_UZANTILAR)]
    return sorted(kareler, key=dogal_sira)


def oku(yol: str):
    """Görüntüyü okur; okunamazsa None döner."""
    try:
        veri = np.fromfile(yol, dtype=np.uint8)
    except OSError:
        return None
    if veri.size == 0:
        return None
    return cv2.imdecode(veri, cv2.IMREAD_COLOR)


def genisletilmis_kesit(kare, kutu, pay: float):
    """Kutunun her yönde `pay` oranında genişletilmiş kesiti (kare sınırında kırpılır)."""
    h, w = kare.shape[:2]
    x1, y1, x2, y2 = kutu
    px, py = pay * (x2 - x1), pay * (y2 - y1)
    return kare[int(max(0, y1 - py)):int(min(h, y2 + py)), int(max(0, x1 - px)):int(min(w, x2 + px))]


def yaz(yol: str, goruntu, kalite: int = 90) -> bool:
    """Görüntüyü yazar (uzantıya göre format seçilir)."""
    uzanti = os.path.splitext(yol)[1] or ".jpg"
    ok, tampon = cv2.imencode(uzanti, goruntu, [cv2.IMWRITE_JPEG_QUALITY, kalite])
    if ok:
        tampon.tofile(yol)
    return ok
