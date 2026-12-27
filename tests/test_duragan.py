from ihlal.duragan import DuraganSuzgec
from ihlal.kurallar import Iz
from ihlal.yaya import YayaAyarlari, YolHaritasi


def iz(i, x, y, guven, boy=80.0):
    return Iz(i, (x - 30, y - 20, x + 30, y + 20), (x, y), boy, "arac", False, guven)


def test_kipirdamayan_dusuk_guvenli_yol_disi_nesne_atilir():
    yol = YolHaritasi(YayaAyarlari())
    for k in range(5):                       # yoldan geçen araç: y=100 şeridi
        yol.ekle(iz(1, 50 + 60 * k, 100, 0.9))
    s = DuraganSuzgec(yol)
    cali = [iz(2, 600, 600, 0.56) for _ in range(5)]
    assert all(s.suz([c]) == [] for c in cali)
    # park etmiş gerçek araç: model emin -> kalır
    assert s.suz([iz(3, 600, 700, 0.89)])
    # yolda duran düşük güvenli araç (uzakta, kuyrukta) -> kalır
    assert s.suz([iz(4, 170, 105, 0.5)])
    # düşük güvenli ama hareket eden araç -> hareket ettikten sonra kalır
    s.suz([iz(5, 600, 500, 0.5)])
    assert s.suz([iz(5, 700, 500, 0.5)])
