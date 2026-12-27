from ihlal.kaza import TUR, KazaDenetimi
from ihlal.kurallar import Iz

DT = 0.1


def iz(i, x, y, gen=100, yuk=60):
    return Iz(i, (x - gen / 2, y - yuk / 2, x + gen / 2, y + yuk / 2), (x, y),
              (gen ** 2 + yuk ** 2) ** 0.5, "arac", False, 0.9)


def calistir(konum, sure=6.0):
    """konum(t) -> [(iz_id, x, y)]; bulunan kazaları döndürür."""
    k, bulunan, t = KazaDenetimi(), [], 0.0
    while t <= sure:
        bulunan += k.guncelle(t, f"k{t:.1f}", [iz(*p) for p in konum(t)])
        t += DT
    return bulunan


def test_yandan_carpma_ve_durma_kazadir():
    def konum(t):
        if t < 2.0:   # 1: sağa, 2: yukarı; ikisi de (500, 500) noktasına gidiyor
            return [(1, 100 + 200 * t, 500), (2, 500, 900 - 200 * t)]
        return [(3, 520, 490)]   # çarpışma: takipçi izleri kaybetti, yeni iz orada duruyor
    bulunan = calistir(konum)
    assert [b.tur for b in bulunan] == [TUR]
    assert 3.0 <= bulunan[0].zaman_s <= 5.5


def test_kesisip_yoluna_devam_eden_araclar_kaza_degil():
    # eğik bakışta kutular üst üste biner ama iki araç da durmadan devam eder
    bulunan = calistir(lambda t: [(1, 100 + 200 * t, 500), (2, 500, 900 - 200 * t)], sure=4.0)
    assert bulunan == []


def test_ayni_yone_giden_kuyruk_kaza_degil():
    def konum(t):   # arka arkaya gelip kırmızıda duran iki araç (kutular çakışıyor)
        x = min(100 + 200 * t, 500)
        return [(1, x, 500), (2, x - 70, 510)]
    assert calistir(konum) == []


def test_bekleyen_aracin_yanindan_gecis_kaza_degil():
    # 2 baştan beri duruyor; 1 onun kutusunun üstünden geçip gidiyor
    assert calistir(lambda t: [(1, 100 + 200 * t, 500), (2, 500, 540)], sure=5.0) == []


def test_onunden_arac_gecen_ve_kirmizida_duran_arac_kaza_degil():
    # 2 yavaşlayıp (500, 520)'de durur; 1 tam o sırada önünden geçip gider (Chiang Mai)
    def konum(t):
        return [(1, 100 + 200 * t, 500), (2, 500, max(520, 900 - 190 * t))]
    assert calistir(konum, sure=7.0) == []


def test_birden_fazla_temas_adayi_hata_vermez():
    # iki ayrı kesişme aynı anda aday olur; biri düşerken liste karşılaştırması hata vermemeli
    def konum(t):
        return [(1, 100 + 200 * t, 500), (2, 500, 900 - 200 * t),
                (3, 1100 + 200 * t, 500), (4, 1500, 900 - 200 * t)]
    assert calistir(konum, sure=5.0) == []


def test_onceden_orada_duran_arac_yeni_iz_alinca_kaza_degil():
    # 5 baştan beri (520, 490)'da park hâlinde; önünden geçen yüzünden kaybolup 3 olarak yeniden bulunur
    def konum(t):
        if t < 2.0:
            return [(1, 100 + 200 * t, 500), (2, 500, 900 - 200 * t)] + ([(5, 520, 490)] if t < 1.5 else [])
        return [(3, 520, 490)]
    assert calistir(konum) == []


def test_onceden_yalnizca_gecen_arac_kazayi_engellemez():
    # 5 çarpışma noktasından temastan önce hızla geçip gitmiş; asıl kaza yine bulunur
    def konum(t):
        if t < 2.0:
            gecen = [(5, 520 + 600 * (t - 0.5), 490)] if 0.5 <= t < 0.8 else []
            return [(1, 100 + 200 * t, 500), (2, 500, 900 - 200 * t)] + gecen
        return [(3, 520, 490)]
    assert [b.tur for b in calistir(konum)] == [TUR]


def test_karsidan_gecip_uzakta_duran_kucuk_arac_kaza_degil():
    # 1 sağa, 2 sola geçer (karşılıklı); 2 kameradan uzaklaşıp küçülür ve uzakta kırmızıda durur:
    # görüntüde temas noktasına yakın ama derinlikte çok uzakta (Tjumen)
    def konum(t):
        bir = [(1, 100 + 200 * t, 500)] if t < 2.6 else []
        if t < 2.5:
            return bir + [(2, 900 - 200 * t, 480, 100 - 25 * max(0, t - 1.5), 60 - 15 * max(0, t - 1.5))]
        return bir + [(2, 400, 480, 25, 15)]
    assert calistir(konum, sure=6.0) == []
