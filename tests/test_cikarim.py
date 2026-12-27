import numpy as np

from ihlal.cikarim import Dizi, _cerceve, _girdi_boyu, _konturlari_birlestir, nms


def test_nms_sinif_bazinda():
    b = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [1, 0, 11, 10], [50, 50, 60, 60]], np.float32)
    g = np.array([0.6, 0.9, 0.5, 0.7], np.float32)
    assert nms(b, g, np.array([0, 0, 1, 0]), 0.5).tolist() == [1, 3, 2]


def test_nms_bos():
    assert len(nms(np.zeros((0, 4)), np.zeros(0), np.zeros(0), 0.5)) == 0


def test_girdi_boyu_32_kati():
    k = np.zeros((720, 1280, 3), np.uint8)
    assert _girdi_boyu([k], 1280) == (736, 1280)
    assert _girdi_boyu([k, k[:500]], 960) == (960, 960)      # farklı boylar: kare girdi


def test_cerceve_ortalar():
    assert _cerceve(720, 1280, 736, 1280) == (720, 1280, 8, 0)


def test_kontur_birlestirme_iki_parcayi_da_tutar():
    a = np.array([[[0, 0]], [[5, 0]], [[5, 5]]])
    b = np.array([[[20, 20]], [[25, 20]], [[25, 25]]])
    c = _konturlari_birlestir([a, b])
    assert c.max() == 25 and c.min() == 0


def test_dizi_secim_ve_zincir():
    d = np.arange(6.0).reshape(3, 2).view(Dizi)
    assert d[np.array([True, False, True])].cpu().numpy().tolist() == [[0, 1], [4, 5]]
