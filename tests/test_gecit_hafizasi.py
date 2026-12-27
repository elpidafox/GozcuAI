"""Doğrulanmış yaya geçitleri, model bir turda kaçırsa da alan olarak kalır."""

import numpy as np

from ihlal.sahne import SahneModeli

KARE = np.array([[100, 100], [200, 100], [200, 140], [100, 140]], float)


def modelsiz():
    s = SahneModeli.__new__(SahneModeli)
    s.olcek, s.gecit_min_gorulme, s._gecitler = 4, 2, []
    return s


def tur(s, cokgenler, M):
    etiket = np.full((100, 100), 255, np.uint8)
    s._gecit_hafizasi(cokgenler, M, etiket, 0)
    return etiket


def test_iki_kez_gorulen_gecit_kacirilinca_kalir():
    s = modelsiz()
    I = np.eye(3)
    tur(s, [KARE], I)
    tur(s, [KARE + 3], I)
    etiket = tur(s, [], I)   # bu tur model kaçırdı
    assert (etiket == 0).sum() > 0


def test_bir_kez_gorulen_gecit_hatirlanmaz():
    s = modelsiz()
    tur(s, [KARE], np.eye(3))
    assert (tur(s, [], np.eye(3)) == 0).sum() == 0


def test_kamera_kayinca_gecit_yeni_konumda_boyanir():
    s = modelsiz()
    I = np.eye(3)
    tur(s, [KARE], I)
    tur(s, [KARE], I)
    kayik = np.array([[1, 0, 40], [0, 1, 0], [0, 0, 1]], float)   # kare -> referans: +40 px
    etiket = tur(s, [], kayik)
    ys, xs = np.nonzero(etiket == 0)
    # Referansta x=100-200 olan geçit bu karede x=60-160 -> etiket ölçeğinde 15-40
    assert xs.min() == 15 and xs.max() == 40
