"""Yanlış tespit eleme: düşük ortalama güven ve sahneye göre çok küçük kutular."""

import numpy as np

from calistir import BoyutFiltresi, sinif_esle
from ihlal.takipci import Takipci


def adim(tk, guven, x=100.0):
    return tk.guncelle([[x, 100.0]], [100.0], ["arac"], [guven])


def test_surekli_dusuk_guvenli_nesne_onaylanmaz():
    # Çimdeki nesne her karede ~0,2 puan alıyor (örnek veride 0,17-0,28)
    tk = Takipci()
    assert all(adim(tk, 0.2) == [] for _ in range(10))


def test_yuksek_guvenli_arac_ucuncu_karede_onaylanir():
    tk = Takipci()
    sonuclar = [adim(tk, 0.8, 100 + 10 * k) for k in range(4)]
    assert sonuclar[0] == [] and sonuclar[1] == []
    assert len(sonuclar[2]) == 1 and len(sonuclar[3]) == 1


def test_onayli_arac_tek_dusuk_puanli_karede_kaybolmaz():
    tk = Takipci()
    for k in range(3):
        adim(tk, 0.8, 100 + 10 * k)
    assert len(adim(tk, 0.16, 130)) == 1


def test_sahneye_gore_kucuk_kutu_elenir():
    f = BoyutFiltresi()
    # Önce sahnenin tipik araç boyu öğrenilir (~100 px, güvenilir tespitler)
    for _ in range(6):
        f.gecenler(np.array([100.0, 105.0]), np.array(["arac", "arac"]), np.array([0.9, 0.8]))
    maske = f.gecenler(np.array([98.0, 20.0, 30.0]), np.array(["arac", "arac", "insan"]),
                       np.array([0.7, 0.2, 0.3]))
    # 20 px "araç" elenir; insanın tipik boyu henüz yok -> filtrelenmez
    assert maske.tolist() == [True, False, True]


def test_ornek_yetersizken_filtre_uygulanmaz():
    f = BoyutFiltresi()
    assert f.gecenler(np.array([10.0]), np.array(["arac"]), np.array([0.2])).tolist() == [True]


def test_siniflar_yalnizca_arac_ve_insan():
    coco = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic light"}
    assert sinif_esle(coco) == {0: "insan", 2: "arac", 3: "arac", 5: "arac", 7: "arac"}
    visdrone = {0: "pedestrian", 1: "people", 2: "bicycle", 3: "car", 4: "van", 5: "truck",
                6: "tricycle", 7: "awning-tricycle", 8: "bus", 9: "motor"}
    assert set(sinif_esle(visdrone).values()) == {"arac", "insan"}
    assert sinif_esle(visdrone)[0] == "insan" and sinif_esle(visdrone)[4] == "arac"
