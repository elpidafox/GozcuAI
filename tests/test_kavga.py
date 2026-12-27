"""Kavga tespiti: yakın kişi kümeleri, bölge kutusu ve pencere kararı (sahte sınıflandırıcıyla)."""

from collections import deque
from types import SimpleNamespace

import numpy as np

from ihlal.kavga import KavgaAyarlari, KavgaDenetimi, bolge_kutusu, kume_bul


def kutu(cx, alt, boy=100.0):
    return [cx - boy * 0.2, alt - boy, cx + boy * 0.2, alt]


def test_yakin_iki_kisi_kume_olur_uzaktaki_olmaz():
    k = np.array([kutu(100, 300), kutu(160, 300), kutu(900, 300)])
    assert kume_bul(k, 1.5) == [[0, 1]]


def test_boyu_cok_farkli_kisiler_yan_yana_gorunse_de_kume_degil():
    # biri kameraya yakın (büyük), diğeri uzakta (küçük) ama görüntüde üst üste
    k = np.array([kutu(100, 400, boy=200), kutu(130, 330, boy=60)])
    assert kume_bul(k, 1.5) == []


def test_bolge_kutusu_kare_icinde_ve_kare_seklinde():
    k = np.array([kutu(20, 120), kutu(60, 120)])
    x1, y1, x2, y2 = bolge_kutusu(k, 1.6, 480, 640)
    assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480
    assert x2 - x1 == y2 - y1


class SahteModel:
    names = {0: "kavga", 1: "normal"}

    def __init__(self, olasilik):
        self.olasilik = olasilik

    def predict(self, girdiler, **_):
        return [SimpleNamespace(probs=SimpleNamespace(data=[self.olasilik, 1 - self.olasilik]))
                for _ in girdiler]


def denetim(olasilik):
    d = KavgaDenetimi.__new__(KavgaDenetimi)
    d.model, d.kavga_no, d.cihaz, d.ayarlar = SahteModel(olasilik), 0, "cpu", KavgaAyarlari()
    d._kareler, d._bolgeler, d._olaylar, d.son_bolgeler = deque(maxlen=16), [], [], []
    return d


def oynat(d, kutular, sure=3.0, dt=0.12):
    kare = np.zeros((480, 640, 3), np.uint8)
    olay, t = [], 0.0
    while t <= sure:
        olay += d.guncelle(t, kare, np.array(kutular), np.full(len(kutular), 0.8))
        t += dt
    return olay


def test_surekli_yuksek_olasilik_tek_olay_uretir():
    olay = oynat(denetim(0.9), [kutu(300, 300), kutu(350, 300)])
    assert len(olay) == 1 and olay[0].kisi_sayisi == 2
    assert olay[0].t >= KavgaAyarlari().pencere * 0.12   # pencere dolmadan karar verilmez


def test_dusuk_olasilik_olay_uretmez():
    assert oynat(denetim(0.3), [kutu(300, 300), kutu(350, 300)]) == []


def test_tek_kisi_siniflandirilmaz():
    assert oynat(denetim(0.99), [kutu(300, 300)]) == []
