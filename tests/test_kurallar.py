"""İhlal kuralları için GPU'suz birim testler (sentetik araç hareketleri)."""

import numpy as np
import pytest

from ihlal import Bolge, IhlalMotoru, Iz, KuralAyarlari

FPS = 10.0
BOY = 50.0   # araç köşegeni (px); 1 boy/s = 50 px/s

KARE = [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]


def calistir(motor, yol, iz_id=1):
    """yol: her kare için (x, y). Oluşan tüm ihlalleri döndürür."""
    ihlaller = []
    for i, (x, y) in enumerate(yol):
        iz = Iz(iz_id, (x - 20, y - 15, x + 20, y + 15), (x, y), BOY)
        ihlaller += motor.guncelle(i / FPS, f"{i}.jpg", [iz])
    return ihlaller


def dogru(baslangic, hiz_boy_s, yon, sure_s):
    """Sabit hızla doğrusal hareket eden aracın kare kare konumları."""
    yon = np.asarray(yon, float) / np.linalg.norm(yon)
    adim = hiz_boy_s * BOY / FPS
    n = int(sure_s * FPS)
    return [tuple(np.asarray(baslangic, float) + yon * adim * k) for k in range(n)]


# ---------------- ters yön ----------------

def ters_yon_bolgesi():
    # İzin verilen yön: +x (soldan sağa)
    return Bolge("yol", "ters_yon", KARE, yon_ok=[[100, 500], [300, 500]])


def test_ters_yonde_giden_arac_ihlal():
    motor = IhlalMotoru([ters_yon_bolgesi()])
    ihl = calistir(motor, dogru((900, 500), 2.0, (-1, 0), 3.0))
    assert [i.tur for i in ihl] == ["ters_yon"]


def test_dogru_yonde_giden_arac_ihlal_degil():
    motor = IhlalMotoru([ters_yon_bolgesi()])
    assert calistir(motor, dogru((100, 500), 2.0, (1, 0), 3.0)) == []


def test_sola_yan_kayan_arac_ters_yon_sayilmaz():
    # 90° dik hareket (şerit değiştirme benzeri) ters yön değildir
    motor = IhlalMotoru([ters_yon_bolgesi()])
    assert calistir(motor, dogru((500, 900), 2.0, (0, -1), 3.0)) == []


def test_ters_yon_kisa_sureli_ise_ihlal_degil():
    # Eşik 1 sn; daha kısa süren ters hareket raporlanmaz (titreme / yanlış eşleşme).
    # Hız ilk 0,3 sn ölçülemediği için 1,1 sn'lik yolda koşul ~0,7 sn sağlanır.
    motor = IhlalMotoru([ters_yon_bolgesi()])
    assert calistir(motor, dogru((900, 500), 2.0, (-1, 0), 1.1)) == []


def test_ihlal_bir_kez_raporlanir():
    motor = IhlalMotoru([ters_yon_bolgesi()])
    ihl = calistir(motor, dogru((990, 500), 1.0, (-1, 0), 10.0))
    assert len(ihl) == 1


# ---------------- yasak park ----------------

def park_bolgesi(sure=5.0):
    return Bolge("otopark", "yasak_park", KARE, sure_s=sure)


def test_sure_asiminda_park_ihlali():
    motor = IhlalMotoru([park_bolgesi(5.0)])
    ihl = calistir(motor, [(500, 500)] * int(7 * FPS))
    assert [i.tur for i in ihl] == ["yasak_park"]
    assert ihl[0].zaman_s >= 5.0


def test_kisa_durma_park_ihlali_degil():
    motor = IhlalMotoru([park_bolgesi(5.0)])
    assert calistir(motor, [(500, 500)] * int(4 * FPS)) == []


def test_hareketli_arac_park_ihlali_degil():
    motor = IhlalMotoru([park_bolgesi(2.0)])
    assert calistir(motor, dogru((100, 500), 1.0, (1, 0), 8.0)) == []


def test_konum_gurultusu_park_kararini_bozmaz():
    # Tespit kutusu birkaç piksel titrese de araç "duruyor" sayılmalı
    rng = np.random.default_rng(0)
    yol = [(500 + rng.normal(0, 2.0), 500 + rng.normal(0, 2.0)) for _ in range(int(7 * FPS))]
    motor = IhlalMotoru([park_bolgesi(5.0)])
    assert [i.tur for i in calistir(motor, yol)] == ["yasak_park"]


# ---------------- emniyet şeridi / yasak bölge ----------------

def test_emniyet_seridinde_giden_arac():
    serit = Bolge("emniyet", "emniyet_seridi", [[0, 450], [1000, 450], [1000, 550], [0, 550]])
    motor = IhlalMotoru([serit])
    ihl = calistir(motor, dogru((50, 500), 2.0, (1, 0), 3.0))
    assert [i.tur for i in ihl] == ["emniyet_seridi"]


def test_emniyet_seridinde_duran_arac_ihlal_degil():
    # Arıza nedeniyle emniyet şeridinde durmak serbesttir
    serit = Bolge("emniyet", "emniyet_seridi", [[0, 450], [1000, 450], [1000, 550], [0, 550]])
    motor = IhlalMotoru([serit])
    assert calistir(motor, [(500, 500)] * int(5 * FPS)) == []


def test_yasak_bolgeye_giris():
    yasak = Bolge("kapali", "yasak_bolge", [[600, 0], [1000, 0], [1000, 1000], [600, 1000]])
    motor = IhlalMotoru([yasak])
    ihl = calistir(motor, dogru((100, 500), 2.0, (1, 0), 8.0))
    assert [i.tur for i in ihl] == ["yasak_bolge"]


def test_bolge_disindaki_arac_ihlal_degil():
    yasak = Bolge("kapali", "yasak_bolge", [[600, 0], [1000, 0], [1000, 1000], [600, 1000]])
    motor = IhlalMotoru([yasak])
    assert calistir(motor, dogru((100, 500), 0.5, (1, 0), 5.0)) == []


# ---------------- genel ----------------

def test_esikler_ayarlanabilir():
    # Duran eşiği yükseltilirse yavaş giden araç da "duruyor" sayılır
    yavas = dogru((100, 500), 1.0, (1, 0), 5.0)
    assert calistir(IhlalMotoru([park_bolgesi(2.0)]), yavas) == []
    ayarli = IhlalMotoru([park_bolgesi(2.0)], KuralAyarlari(duran_esik=2.0))
    assert [i.tur for i in calistir(ayarli, yavas)] == ["yasak_park"]


def test_ters_yon_bolgesi_ok_olmadan_tanimlanamaz():
    with pytest.raises(ValueError):
        Bolge("yol", "ters_yon", KARE)


def test_gecersiz_bolge_turu():
    with pytest.raises(ValueError):
        Bolge("x", "hiz_siniri", KARE)


def test_sabit_kamerada_hic_kipirdamayan_arac_park_ihlali_almaz():
    motor = IhlalMotoru([park_bolgesi(5.0)], KuralAyarlari(park_hareket_sart=True))
    assert calistir(motor, [(500, 500)] * int(8 * FPS)) == []
    # gelip duran araç ihlal alır
    motor = IhlalMotoru([park_bolgesi(5.0)], KuralAyarlari(park_hareket_sart=True))
    yol = dogru((200, 500), 2.0, (1, 0), 3.0)
    ihl = calistir(motor, yol + [yol[-1]] * int(7 * FPS))
    assert [i.tur for i in ihl] == ["yasak_park"]
