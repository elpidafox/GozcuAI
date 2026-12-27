"""Yaya geçidi dışından yola giren yaya (sabit kamera)."""

from ihlal import Iz
from ihlal.yaya import YayaDenetimi

FPS = 10.0


def araclar():
    """Taban bölgeleri y 520-600 bandında (x 0-2000) 20 aracın geçtiği yol."""
    return [Iz(100 + i, (x, 400, x + 120, 600), (x + 60, 500), 220.0)
            for i in range(20) for x in range(0, 1900, 40)]


class Gecit:
    """x 900-1000 arası yaya geçidi."""
    adlar = {0: "yaya_gecidi"}

    def sinif(self, p):
        return "yaya_gecidi" if 900 <= p[0] <= 1000 else None


def yuru(denetim, x, y_baslangic, y_bitis, n=40, yol=True):
    """Yaya ayağı (kutu alt orta) y_baslangic -> y_bitis yürür."""
    if yol:
        denetim.guncelle(0.0, "0.jpg", [], araclar())
    ihl = []
    for k in range(n):
        y = y_baslangic + (y_bitis - y_baslangic) * k / (n - 1)
        iz = Iz(7, (x - 10, y - 40, x + 10, y), (x, y - 20), 45.0, sinif="insan")
        ihl += denetim.guncelle(k / FPS, f"{k}.jpg", [iz])
    return ihl


def test_gecit_disindan_yola_giren_yaya_yakalanir():
    ihl = yuru(YayaDenetimi(Gecit()), 400, 480, 575)
    assert [(i.iz_id, i.tur) for i in ihl] == [(7, "yaya_gecit_disi")]


def test_gecitten_gecen_yaya_ihlal_degil():
    assert yuru(YayaDenetimi(Gecit()), 950, 480, 575) == []


def test_kaldirimda_yuruyen_yaya_ihlal_degil():
    # y = 300: araç geçmeyen alan (kaldırım)
    assert yuru(YayaDenetimi(Gecit()), 400, 280, 320) == []


def test_yol_ogrenilmeden_karar_verilmez():
    assert yuru(YayaDenetimi(Gecit()), 400, 480, 575, yol=False) == []


def test_yolda_kipirdamayan_insan_ihlal_degil():
    # Kaldırım babası / duba insan sanılırsa: yolda ama 4 sn boyunca hiç hareket etmez
    assert yuru(YayaDenetimi(Gecit()), 400, 560, 560) == []


def test_yol_maskesi_yukari_payi_kisilir():
    """Yol maskesi aşağı ve yana genişler, yukarı (bina/gökyüzü tarafı) ayrıca kısılabilir."""
    import numpy as np
    from ihlal.yaya import YayaAyarlari, YolHaritasi
    y = YolHaritasi(YayaAyarlari(min_toplam_arac=0))
    y.sayim[(10, 10)] = 3            # 160..176 px hücresi
    m = y.maske(400, 400, 1.0, genislet=0.1, genislet_yukari=0.0)
    ys, xs = np.nonzero(m)
    assert ys.min() >= 159 and ys.max() >= 210      # yukarı pay yok, aşağı ~40 px
    assert xs.min() <= 125 and xs.max() >= 210      # iki yana ~40 px
