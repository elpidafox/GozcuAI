"""Kamera hareketi dengeleyicisi: bilinen bir kaydırma/döndürme geri bulunmalı."""

import cv2
import numpy as np

from ihlal import Dengeleyici, donustur


def dokulu_goruntu(h=540, w=960, tohum=0):
    rng = np.random.default_rng(tohum)
    img = np.full((h, w, 3), 90, np.uint8)
    for _ in range(400):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(3, 12))
        cv2.circle(img, (x, y), r, tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_oteleme_geri_bulunur():
    buyuk = dokulu_goruntu(700, 1200)
    d = Dengeleyici()
    d.guncelle(buyuk[50:590, 50:1010])
    # Kamera 12 px sağa, 7 px aşağı kaydı -> görüntü içeriği sola/yukarı kayar
    M = d.guncelle(buyuk[57:597, 62:1022])
    # Yeni karedeki (100, 100) noktası referansta (112, 107) olmalı
    p = donustur(M, [[100, 100]])[0]
    assert np.allclose(p, [112, 107], atol=0.5)


def test_donme_zincirlenir():
    img = dokulu_goruntu()
    h, w = img.shape[:2]
    d = Dengeleyici()
    d.guncelle(img)
    for aci in (2, 4, 6):   # her karede 2° daha dönmüş
        R = cv2.getRotationMatrix2D((w / 2, h / 2), aci, 1.0)
        M = d.guncelle(cv2.warpAffine(img, R, (w, h), borderMode=cv2.BORDER_REFLECT))
    # Son karede merkez etrafında 6° dönmüş bir nokta referansa geri dönmeli
    R3 = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), 6, 1.0), [0, 0, 1]])
    ref = np.array([[300.0, 200.0]])
    kare_noktasi = donustur(R3, ref)
    assert np.allclose(donustur(M, kare_noktasi), ref, atol=1.5)


def test_dokusuz_karede_kopma_sayilir():
    d = Dengeleyici()
    bos = np.full((540, 960, 3), 128, np.uint8)
    d.guncelle(bos)
    M = d.guncelle(bos)
    assert d.kopma_sayisi == 1
    assert np.allclose(M, np.eye(3))
