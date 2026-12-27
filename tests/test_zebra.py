"""Yaya geçidi (zebra) doğrulaması: sentetik yukarıdan görünüm."""

import cv2
import numpy as np

from ihlal.zebra import zebra_incele, zebra_mi

ALAN = np.array([[100, 200], [700, 200], [700, 320], [100, 320]], np.float32)   # 600 x 120 px


def asfalt():
    rng = np.random.default_rng(0)
    img = np.full((500, 800, 3), 70, np.uint8)
    return np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)


def zebra(img, x0=110, x1=690, en=20, bosluk=22, kayip=()):
    """Dikey çubuklar (çubuk boyu = geçit eni 100 px); 'kayip' sıradaki çubuklar araç altında."""
    for i, x in enumerate(range(x0, x1 - en, en + bosluk)):
        if i not in kayip:
            cv2.rectangle(img, (x, 210), (x + en, 310), (230, 230, 230), -1)
    return img


def test_zebra_kabul():
    assert zebra_incele(zebra(asfalt()), ALAN) == "zebra"


def test_ustunde_arac_olan_zebra_kabul():
    # Birkaç çubuk araç altında: aralıklar temel aralığın katı olur
    assert zebra_mi(zebra(asfalt(), kayip=(3, 4, 9)), ALAN)


def test_duz_asfalt_red():
    assert not zebra_mi(asfalt(), ALAN)


def test_tek_beyaz_leke_red():
    img = asfalt()
    cv2.rectangle(img, (300, 220), (420, 300), (240, 240, 240), -1)   # beyaz araç / çatı
    assert not zebra_mi(img, ALAN)


def test_duzensiz_cubuklar_red():
    img = asfalt()
    rng = np.random.default_rng(1)
    for _ in range(8):   # rastgele yön ve konumda kısa parlak parçalar (cephe, gölge)
        x, y = int(rng.integers(120, 650)), int(rng.integers(215, 300))
        aci = float(rng.uniform(0, 180))
        d = np.array([np.cos(np.radians(aci)), np.sin(np.radians(aci))]) * 40
        cv2.line(img, (int(x - d[0]), int(y - d[1])), (int(x + d[0]), int(y + d[1])), (230, 230, 230), 8)
    assert not zebra_mi(img, ALAN)


def test_park_yeri_cizgileri_red():
    # İnce, seyrek çizgiler (park yerleri): düzenli ama çubuk eni aralığa göre çok küçük
    img = asfalt()
    for x in range(110, 690, 40):
        cv2.rectangle(img, (x, 210), (x + 5, 310), (230, 230, 230), -1)
    assert zebra_incele(img, ALAN).startswith("ince_cizgi")


def test_yan_yana_park_etmis_beyaz_araclar_red():
    # Beyaz araç sırası: "çubuklar" kalın ve düzenli, ama boyu aralığın ~2 katı
    img = asfalt()
    for x in range(110, 650, 54):
        cv2.rectangle(img, (x, 215), (x + 32, 305), (235, 235, 235), -1)
    assert zebra_incele(img, ALAN).startswith("kisa_cubuk")
