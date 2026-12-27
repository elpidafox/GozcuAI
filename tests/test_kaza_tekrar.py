"""Aynı kazanın farklı yöntemlerle iki kez yazılmaması ve kanıt dosyası adlarının çakışmaması."""

from types import SimpleNamespace

from calistir import olay_adi, yakinda_kaza


def test_yakinda_kaza():
    son = [(10.0, (100, 100, 300, 200))]
    assert yakinda_kaza(son, 11.5, (150, 120, 250, 190), 10, 1, 1)          # aynı yer, az sonra
    assert not yakinda_kaza(son, 21.0, (150, 120, 250, 190), 10, 1, 1)      # süre geçti
    assert not yakinda_kaza(son, 11.5, (900, 120, 1000, 190), 10, 1, 1)     # başka yerde başka kaza


def test_ayni_karedeki_iki_kazanin_dosyasi_ayri():
    ih, kullanilan = SimpleNamespace(tur="kaza", bolge="siniflandirici", iz_id=0), set()
    assert olay_adi(ih, "000040", kullanilan) == "kaza_siniflandirici_id0_000040"
    assert olay_adi(ih, "000040", kullanilan) == "kaza_siniflandirici_id0_000040_2"
