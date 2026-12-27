"""Kısa süre görünen araçlar da (drone hızlı geçerken) şerit geçişi için kontrol edilmeli."""

from tests.test_serit import FPS, motor_ve_serit, oynat


def test_iki_saniye_gorunen_aracin_gecisi_yakalanir():
    # Araç yalnızca 2 sn görünüyor (3 sn'lik pencere dolmuyor) ve bu sürede
    # sürekli çizgiyi (y=400) 0,3 boy yukarıdan 0,3 boy aşağıya geçiyor
    motor, _ = motor_ve_serit()
    n = int(2.0 * FPS)
    yol = [(100 + 40 * k, 370 + 60 * k / (n - 1)) for k in range(n)]
    assert [i.tur for i in oynat(motor, yol)] == ["serit_ihlali"]


def test_bir_saniyeden_kisa_gorunen_arac_icin_karar_verilmez():
    motor, _ = motor_ve_serit()
    n = int(0.8 * FPS)
    yol = [(100 + 40 * k, 340 + 120 * k / (n - 1)) for k in range(n)]
    assert oynat(motor, yol) == []
