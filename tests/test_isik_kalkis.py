"""Kırmızı ışık: kırmızıda bekleyip ışık kırmızıyken kalkan araç (durma çizgisi gerekmez)."""

from tests.test_isik import SahteIsik, oynat


def kalkan(k, kalkis_karesi, hiz=15.0):
    """Araç s=400'de bekler, kalkis_karesi'nden sonra görüntüde yukarı doğru gider."""
    return [(1, 400 + max(0, k - kalkis_karesi) * hiz, 500)]


def test_kirmizida_bekleyip_kirmizida_kalkan_yakalanir():
    isik = SahteIsik(kirmizi_bas=0.0, yesil_bas=30.0)
    _, ihl = oynat(lambda k: kalkan(k, 30), 80, isik)
    assert [(i.tur, i.bolge, i.iz_id) for i in ihl] == [("kirmizi_isik", "isik-kalkis", 1)]
    assert 3.5 <= ihl[0].zaman_s <= 6.0      # 3 sn'de kalktı, 3 araç boyu gidince yazıldı


def test_yesil_yaninca_kalkan_ihlal_degil():
    isik = SahteIsik(kirmizi_bas=0.0, yesil_bas=2.9)
    _, ihl = oynat(lambda k: kalkan(k, 30), 80, isik)
    assert ihl == []


def test_kuyrukta_biraz_ilerleyip_duran_ihlal_degil():
    isik = SahteIsik(kirmizi_bas=0.0, yesil_bas=30.0)
    # 3. saniyede 1,5 araç boyu ilerler ve yine durur; sonra bir kez daha
    def senaryo(k):
        s = 400 + min(max(0, k - 30) * 9.0, 90) + min(max(0, k - 80) * 9.0, 90)
        return [(1, s, 500)]
    _, ihl = oynat(senaryo, 150, isik)
    assert ihl == []


def test_durmadan_gecen_arac_kalkis_ihlali_almaz():
    # hiç beklemeyen araç için bu kural çalışmaz (o durum durma çizgisi kuralının işi)
    isik = SahteIsik(kirmizi_bas=0.0, yesil_bas=30.0)
    _, ihl = oynat(lambda k: [(1, 100 + k * 15.0, 500)], 100, isik)
    assert ihl == []
