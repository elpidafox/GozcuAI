"""Sabit kamera: geçit alanı turlar arasında oylanır, yol dışındaki alanlar atılır."""

import numpy as np

from ihlal.isik import IsikDurumu
from ihlal.sahne import SahneModeli
from ihlal.yaya import YayaAyarlari, YolHaritasi
from ihlal import Iz


def modelsiz(yol=None):
    s = SahneModeli.__new__(SahneModeli)
    s.olcek, s.sabit, s.oy_orani, s.oy_min_tur = 4, True, 0.5, 4
    s._oy, s._tur, s.yol_maskesi, s.yol_min_ortusme = None, 0, yol, 0.15
    return s


def tur(s, *dikdortgenler):
    etiket = np.full((100, 100), 255, np.uint8)
    for x1, y1, x2, y2 in dikdortgenler:
        etiket[y1:y2, x1:x2] = 0
    s._gecit_oyla(etiket, 0)
    return etiket


GERCEK, YANLIS = (10, 10, 40, 20), (60, 60, 80, 70)


def test_bir_iki_turda_gorunen_alan_gecit_sayilmaz():
    s = modelsiz()
    for _ in range(4):
        tur(s, GERCEK)
    etiket = tur(s, GERCEK, YANLIS)   # 5 turun yalnızca birinde
    assert etiket[15, 20] == 0 and etiket[65, 70] == 255


def test_surekli_gorulen_gecit_kacirildigi_turda_kalir():
    s = modelsiz()
    for _ in range(6):
        tur(s, GERCEK)
    assert tur(s)[15, 20] == 0   # bu tur araç üstünden geçiyor, model kaçırdı


def test_ilk_turlarda_modelin_alani_kullanilir():
    assert tur(modelsiz(), GERCEK)[15, 20] == 0


def test_yol_disindaki_gecit_alani_atilir():
    def yol(h, w, olcek):
        m = np.zeros((h, w), np.uint8)
        m[0:30, :] = 255   # yol yalnızca üstte
        return m
    s = modelsiz(yol)
    for _ in range(5):
        etiket = tur(s, GERCEK, YANLIS)
    assert etiket[15, 20] == 0 and etiket[65, 70] == 255


def test_yol_haritasi_olgunlasmadan_alan_atilmaz():
    s = modelsiz(lambda h, w, olcek: None)
    for _ in range(5):
        etiket = tur(s, YANLIS)
    assert etiket[65, 70] == 0


def test_yol_haritasi_maskesi():
    a = YayaAyarlari(min_toplam_arac=3, yol_min_arac=3)
    y = YolHaritasi(a)
    assert y.maske(50, 50, 4) is None
    for i in range(3):
        y.ekle(Iz(i, (80, 40, 160, 120), (120, 80), 80.0, "arac"))
    assert y.maske(50, 50, 4) is None            # hiç kıpırdamayan araç (park) yol sayılmaz
    for i in range(3):
        y.ekle(Iz(i, (0, 40, 80, 120), (40, 80), 80.0, "arac"))     # araç geldi...
        y.ekle(Iz(i, (80, 40, 160, 120), (120, 80), 80.0, "arac"))  # ...ve buradan geçti
    m = y.maske(50, 50, 4)
    assert m[25, 30] == 255 and m[5, 5] == 0   # kutunun tabanı yol, uzak köşe değil


def isik():
    d = IsikDurumu.__new__(IsikDurumu)
    d.ayarlar = __import__("ihlal.isik", fromlist=["IsikAyarlari"]).IsikAyarlari()
    d.durum, d.kirmizi_basi, d._son_kesin = None, None, -1e9
    d.gecmis, d.benzetim, d.benzetimde = [], [], False
    return d


def test_benzetim_araliginda_isik_kirmizi_sayilir():
    d = isik()
    d.benzetim = [(10.0, 20.0)]
    d._durumu_guncelle(["yesil"], 5.0)
    assert d.durum == "yesil" and not d.benzetimde
    d._durumu_guncelle(["yesil"], 12.0)
    assert d.durum == "kirmizi" and d.benzetimde and d.kirmizi_basi == 12.0
    d._durumu_guncelle(["yesil"], 21.0)
    assert d.durum == "yesil" and not d.benzetimde


def test_isik_ozeti_sureleri_toplar():
    d = isik()
    for t, r in [(0, "kirmizi"), (4, "kirmizi"), (5, "yesil"), (9, "yesil")]:
        d._durumu_guncelle([r], float(t))
    assert d.ozet(10.0) == {"kirmizi": 5.0, "yesil": 5.0}


def test_cizgi_orani_zebra_duz_asfalt_ve_parlak_yuzey():
    import cv2
    from ihlal.sahne import cizgi_orani
    cokgen = np.array([[40, 40], [360, 40], [360, 160], [40, 160]])
    asfalt = np.full((200, 400), 90, np.uint8)
    zebra = asfalt.copy()
    for x in range(50, 350, 40):
        cv2.rectangle(zebra, (x, 45), (x + 18, 155), 230, -1)
    parlak = np.full((200, 400), 220, np.uint8)   # bina cephesi gibi: açık yüzeyde ince koyu çizgiler
    for x in range(45, 360, 40):
        cv2.rectangle(parlak, (x, 40), (x + 3, 160), 40, -1)
    assert 0.25 <= cizgi_orani(zebra, cokgen) <= 0.7
    assert cizgi_orani(asfalt, cokgen) < 0.05
    assert cizgi_orani(parlak, cokgen) > 0.75
