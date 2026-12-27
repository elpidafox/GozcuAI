"""Kaza sınıflandırıcısı: araç kümeleri ve pencere kararı (sahte sınıflandırıcıyla)."""

from collections import deque
from types import SimpleNamespace

import numpy as np

from ihlal.kaza_siniflandirici import KazaSinifAyarlari, KazaSiniflandirici, arac_kumeleri


class SahteModel:
    names = {0: "kaza", 1: "normal"}

    def __init__(self, olasilik):
        self.olasilik = olasilik

    t = 0.0

    def predict(self, girdiler, **_):
        p = self.olasilik(self.t) if callable(self.olasilik) else self.olasilik
        return [SimpleNamespace(probs=SimpleNamespace(data=[p, 1 - p])) for _ in girdiler]


def siniflandirici(*olasiliklar, dogrulama=False):
    d = KazaSiniflandirici.__new__(KazaSiniflandirici)
    d.modeller, d.kaza_no, d.cihaz = [SahteModel(o) for o in olasiliklar], [0] * len(olasiliklar), "cpu"
    d.ayarlar = KazaSinifAyarlari(durus_dogrulama=dogrulama)
    d._kareler, d._bolgeler, d._olaylar, d.son_bolgeler, d._son_ham = deque(maxlen=16), [], [], [], []
    d._arac_gecmisi, d._adaylar = deque(), []
    return d


def oynat(d, kutular, sure=3.0, dt=0.12):
    """kutular: sabit liste ya da t -> kutu listesi döndüren fonksiyon."""
    kare = np.zeros((480, 640, 3), np.uint8)
    olay, t = [], 0.0
    while t <= sure:
        k = kutular(t) if callable(kutular) else kutular
        for m in d.modeller:
            m.t = t
        olay += d.guncelle(t, kare, np.array(k, float).reshape(-1, 4), np.full(len(k), 0.8))
        t += dt
    return olay


def test_tek_arac_da_kume_yakin_araclar_birlikte():
    k = np.array([[100, 100, 200, 160], [150, 100, 250, 160], [500, 300, 600, 360]], float)
    kumeler = sorted(sorted(x) for x in arac_kumeleri(k))
    assert kumeler == [[0, 1], [2]]


def test_surekli_yuksek_olasilik_tek_olay():
    olay = oynat(siniflandirici(0.99), [[200, 200, 300, 260], [250, 200, 350, 260]])
    assert len(olay) == 1 and olay[0].arac_sayisi == 2


def test_dusuk_olasilik_olay_yok():
    assert oynat(siniflandirici(0.4), [[200, 200, 300, 260]]) == []


def test_uzaktaki_kucuk_arac_taranmaz():
    assert oynat(siniflandirici(0.99), [[300, 300, 310, 306]]) == []


def _gelip_duran(t):
    """İki araç sağdan/soldan gelir, 1,5. sn'de çarpışıp olduğu yerde kalır."""
    x = min(t, 1.5)
    return [[60 + 100 * x, 200, 160 + 100 * x, 260], [440 - 100 * x, 200, 540 - 100 * x, 260]]


def _gecip_giden(t):
    """İki araç yan yana gelir, üst üste biner ve yoluna devam eder (durmaz)."""
    return [[60 + 100 * t, 200, 160 + 100 * t, 260], [440 - 100 * t, 200, 540 - 100 * t, 260]]


def test_durus_dogrulamasi_carpisip_duran_araclari_yazar():
    # sınıflandırıcı temas anında (1,3. sn'den sonra) kaza der
    olay = oynat(siniflandirici(lambda t: 0.99 if t >= 1.3 else 0.1, dogrulama=True), _gelip_duran, sure=5.0)
    assert len(olay) == 1


def test_durus_dogrulamasi_gecip_giden_araclari_yazmaz():
    assert oynat(siniflandirici(lambda t: 0.99 if t >= 1.3 else 0.1, dogrulama=True), _gecip_giden, sure=5.0) == []


def test_durus_dogrulamasi_onceden_duran_araci_saymaz():
    # bölgede baştan beri park etmiş araç: alarmdan önce de oradaydı, kaza kanıtı değildir
    assert oynat(siniflandirici(0.99, dogrulama=True), [[200, 200, 300, 260]], sure=5.0) == []


def test_durus_dogrulamasi_onunden_yaya_gecen_park_aracini_saymaz():
    # park aracı tam alarmdan 1 sn önce (yaya önünden geçerken) görülmedi; daha önce hep oradaydı
    from ihlal.kaza_siniflandirici import KazaSinifAyarlari, durus_dogrulandi
    park = [200, 200, 300, 260]
    gecmis = [(round(0.1 * i, 1), [] if 1.8 <= 0.1 * i <= 2.2 else [park]) for i in range(51)]
    a = KazaSinifAyarlari()
    assert not durus_dogrulandi(gecmis, 3.0, (150, 150, 350, 310), 5.0, a)
    a.yeni_gelen_gecmis_s = 0.0   # eski davranış: yalnızca 1 sn önceki kareye bakar
    assert durus_dogrulandi(gecmis, 3.0, (150, 150, 350, 310), 5.0, a)


def test_cok_emin_alarm_durus_beklemeden_yazilir():
    # araçlar durmadan geçip gidiyor ama model art arda 3 tur çok emin: doğrulamasız yazılır
    olay = oynat(siniflandirici(lambda t: 0.9995 if t >= 1.3 else 0.1, dogrulama=True), _gecip_giden, sure=5.0)
    assert len(olay) == 1 and olay[0].t < 2.0


def test_kisa_sureli_cok_emin_alarm_dogrulamasiz_yazilmaz():
    # yalnızca 2 tur çok emin: doğrulama gerekir, araçlar durmadığı için yazılmaz
    def p(t):
        return 0.9995 if 1.3 <= t < 1.3 + 2 * 0.12 - 1e-6 else 0.1
    assert oynat(siniflandirici(p, dogrulama=True), _gecip_giden, sure=5.0) == []


def test_dogrulamasiz_kapaliyken_hata_vermez():
    d = siniflandirici(lambda t: 0.9995 if t >= 1.3 else 0.1, dogrulama=True)
    d.ayarlar.dogrulamasiz_pencere = 0
    assert oynat(d, _gecip_giden, sure=5.0) == []


def test_birden_cok_modelin_ortalamasi_alinir():
    arac = [[200, 200, 300, 260], [250, 200, 350, 260]]
    assert len(oynat(siniflandirici(0.99, 0.98), arac)) == 1
    assert oynat(siniflandirici(0.99, 0.4), arac) == []      # tek modelin yanılması elenir
