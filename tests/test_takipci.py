"""Takipçi: hızlı, kutuları örtüşmeyen araçlar da kimliğini korumalı."""

import numpy as np

from ihlal.takipci import Takipci

BOY = 100.0


def kareler(*araclar, n=10):
    """Her araç (baslangic, kare_basi_yer_degistirme). Kare kare merkez listesi döndürür."""
    return [[np.add(b, np.multiply(v, k)) for b, v in araclar] for k in range(n)]


def calistir(t, akis, kacir=()):
    gecmis = []   # her kare: {iz_id: tespit_indeksi}
    for k, merkezler in enumerate(akis):
        if k in kacir:
            merkezler = merkezler[1:]   # ilk aracın tespiti bu karede kaçtı
        r = t.guncelle(merkezler, [BOY] * len(merkezler), ["otomobil"] * len(merkezler))
        gecmis.append({i: d for i, d, _ in r})
    return gecmis


def test_hizli_arac_tek_kimlikle_izlenir():
    # Kare başına 80 px = 0,8 araç boyu (kutular IoU ile eşleşemeyecek kadar kayar)
    g = calistir(Takipci(), kareler(((100, 500), (80, 0))))
    idler = {i for kare in g for i in kare}
    assert len(idler) == 1
    assert all(len(kare) == 1 for kare in g[2:])   # 3. kareden itibaren onaylı


def test_zit_yonlu_iki_serit_karismaz():
    # Üst şerit sola, alt şerit sağa gidiyor; aralarında 1,2 boy
    akis = kareler(((900, 400), (-70, 0)), ((100, 520), (70, 0)), n=12)
    g = calistir(Takipci(), akis)
    for kare in g[2:]:
        assert len(kare) == 2
        # 0. tespit hep aynı izde, 1. tespit hep aynı izde kalmalı
    ilk = {d: i for i, d in g[2].items()}
    for kare in g[3:]:
        assert {d: i for i, d in kare.items()} == ilk


def test_kacan_tespitten_sonra_kimlik_korunur():
    g = calistir(Takipci(), kareler(((100, 500), (60, 0)), ((100, 900), (0, 0))), kacir={5, 6})
    once = {d: i for i, d in g[4].items()}[0]
    sonra = {d: i for i, d in g[8].items()}[0]
    assert once == sonra


def test_tek_karelik_yanlis_tespit_onaylanmaz():
    t = Takipci()
    r = t.guncelle([[500, 500]], [BOY], ["otomobil"])
    assert r == []
    for _ in range(3):
        r = t.guncelle(np.empty((0, 2)), [], [])
    assert r == []
