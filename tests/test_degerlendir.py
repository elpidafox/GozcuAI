"""Değerlendirme ölçütünün doğruluğu (bilinen sonuçlu sentetik örnekler)."""

import numpy as np

from egitim.degerlendir import _ap, _eslestir, _iou


def test_iou():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert np.allclose(_iou(a, b), [[1.0, 50 / 150, 0.0]])


def test_kusursuz_tahmin_ap_bir():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    tp = _eslestir(gt.copy(), np.array([0, 0]), np.array([0.9, 0.8]), gt, np.array([0, 0]))
    ap, p, r, _ = _ap(tp, np.array([0.9, 0.8]), 2)
    assert np.allclose(ap, 1.0) and p == 1.0 and r == 1.0


def test_yanlis_sinif_eslesmez():
    gt = np.array([[0, 0, 10, 10]], float)
    tp = _eslestir(gt.copy(), np.array([1]), np.array([0.9]), gt, np.array([0]))
    assert not tp.any()


def test_ayni_nesneye_iki_tahmin_biri_yanlis():
    # İki tahmin aynı nesnede: yalnızca yüksek güvenli olan TP
    gt = np.array([[0, 0, 10, 10]], float)
    tah = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float)
    tp = _eslestir(tah, np.array([0, 0]), np.array([0.6, 0.9]), gt, np.array([0]))
    assert tp[:, 0].tolist() == [False, True]


def test_yarim_duyarlilik():
    # 2 gerçek nesneden yalnızca biri bulundu, yanlış tahmin yok -> AP50 ~ 0,5
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    tp = _eslestir(gt[:1].copy(), np.array([0]), np.array([0.9]), gt, np.array([0, 0]))
    ap, p, r, _ = _ap(tp, np.array([0.9]), 2)
    assert abs(ap[0] - 0.5) < 0.02 and p == 1.0 and r == 0.5


def test_kayma_iou_esiklerini_etkiler():
    # IoU = 68/100 = 0,68: 0,50-0,65 eşiklerinde doğru, üstünde yanlış
    gt = np.array([[0, 0, 10, 10]], float)
    tah = np.array([[0, 0, 10, 6.8]], float)
    tp = _eslestir(tah, np.array([0]), np.array([0.9]), gt, np.array([0]))
    assert tp[0].tolist() == [True, True, True, True, False, False, False, False, False, False]
