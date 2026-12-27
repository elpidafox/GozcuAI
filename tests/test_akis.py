"""Öğrenilmiş trafik akışıyla ters yön tespiti (bölge çizmeden)."""

import numpy as np

from ihlal import IhlalMotoru, Iz
from ihlal.akis import AkisHaritasi

FPS = 10.0
BOY = 50.0


class Sahne:
    """Sentetik iki şeritli yol: araçlar kare kare ilerletilir."""

    def __init__(self):
        self.araclar = {}   # iz_id -> (konum, kare başı yer değiştirme, başlama karesi)

    def ekle(self, iz_id, baslangic, hiz_boy_s, yon, kare):
        yon = np.asarray(yon, float) / np.linalg.norm(yon)
        self.araclar[iz_id] = (np.asarray(baslangic, float), yon * hiz_boy_s * BOY / FPS, kare)

    def oynat(self, motor, n_kare, x_sinir=(0, 3000)):
        ihlaller = []
        for k in range(n_kare):
            izler = []
            for iz_id, (p0, v, k0) in self.araclar.items():
                if k < k0:
                    continue
                p = p0 + v * (k - k0)
                if not (x_sinir[0] <= p[0] <= x_sinir[1]):
                    continue
                izler.append(Iz(iz_id, (p[0] - 20, p[1] - 15, p[0] + 20, p[1] + 15), tuple(p), BOY))
            ihlaller += motor.guncelle(k / FPS, f"{k}.jpg", izler)
        return ihlaller


def iki_yonlu_yol(s: Sahne, n_arac=8):
    """Üst şerit (y=500) sağa, alt şerit (y=560) sola akar; araçlar 1 sn arayla girer."""
    for i in range(n_arac):
        s.ekle(100 + i, (0, 500), 3.0, (1, 0), i * 10)
        s.ekle(200 + i, (3000, 560), 3.0, (-1, 0), i * 10)


def test_normal_trafikte_ters_yon_yok():
    s = Sahne()
    iki_yonlu_yol(s)
    motor = IhlalMotoru(akis=AkisHaritasi())
    assert s.oynat(motor, 300) == []


def test_ust_seritte_sola_giden_arac_yakalanir():
    s = Sahne()
    iki_yonlu_yol(s)
    s.ekle(999, (3000, 500), 3.0, (-1, 0), 120)   # akış öğrenildikten sonra, sağa akan şeritte sola
    motor = IhlalMotoru(akis=AkisHaritasi())
    ihl = s.oynat(motor, 300)
    assert [(i.iz_id, i.tur, i.bolge) for i in ihl] == [(999, "ters_yon", "akis")]


def test_akis_ogrenilmeden_karar_verilmez():
    # Yolda tek araç varken (karşılaştıracak trafik yok) ters yön iddia edilmez
    s = Sahne()
    s.ekle(1, (3000, 500), 3.0, (-1, 0), 0)
    motor = IhlalMotoru(akis=AkisHaritasi())
    assert s.oynat(motor, 100) == []


def test_ters_giden_arac_kendi_oyuyla_kendini_aklamaz():
    # Ters araç yavaş gidip hücrelerine çok oy bıraksa da her araç hücrede tek oy sayılır
    s = Sahne()
    iki_yonlu_yol(s)
    s.ekle(999, (3000, 500), 1.0, (-1, 0), 120)
    motor = IhlalMotoru(akis=AkisHaritasi())
    assert any(i.iz_id == 999 for i in s.oynat(motor, 400))


def test_sahne_degisince_akis_sifirlanir():
    s = Sahne()
    iki_yonlu_yol(s)
    akis = AkisHaritasi()
    motor = IhlalMotoru(akis=akis)
    s.oynat(motor, 200)
    assert akis.hucre is not None
    motor.sahne_degisti()
    assert akis.hucre is None
    assert akis.beklenen_yon((1500, 500), -1, 30.0) is None


def test_karisik_hucrede_karar_verilmez():
    a = AkisHaritasi()
    a.hucre = 100.0
    for i in range(3):
        a.ogren(i, (50, 50), (1, 0), 100, 0.0)
    for i in range(3, 6):
        a.ogren(i, (50, 50), (-1, 0), 100, 0.0)
    assert a.beklenen_yon((50, 50), -1, 0.0) is None


class SahteSahne:
    """Sahne modeli yerine: y < sinir_y olan her nokta verilen sınıftadır."""

    def __init__(self, sinif, sinir_y=10_000):
        self.ad, self.sinir_y = sinif, sinir_y
        self.adlar = {0: sinif}

    def sinif(self, p):
        return self.ad if p[1] < self.sinir_y else None


def test_trafigin_aktigi_alan_refuj_sayilmaz():
    # Model tüm yolu refüj sanmış (drone görüntüsünde görüldü): olağan trafik ihlal değildir
    s = Sahne()
    iki_yonlu_yol(s, n_arac=30)
    motor = IhlalMotoru(akis=AkisHaritasi(), sahne=SahteSahne("refuj"),
                         sahne_kurallari={"refuj": "yasak_bolge"})
    assert [i for i in s.oynat(motor, 500) if i.tur == "yasak_bolge"] == []


def _yol_refuj_motoru():
    sahne = SahteSahne("refuj")
    sahne.sinif = lambda p: "refuj" if p[1] > 650 else None   # y > 650: refüj, araçlar girmiyor
    return IhlalMotoru(akis=AkisHaritasi(), sahne=sahne, sahne_kurallari={"refuj": "yasak_bolge"})


def _oynat_ek(s, motor, n_kare, ek):
    """Sahne araçlarına ek olarak ek(k) -> (iz_id, konum) | None ile verilen bir araç."""
    ihlaller = []
    for k in range(n_kare):
        izler = []
        for iz_id, (p0, v, k0) in s.araclar.items():
            if k >= k0:
                p = p0 + v * (k - k0)
                if 0 <= p[0] <= 3000:
                    izler.append(Iz(iz_id, (p[0] - 20, p[1] - 15, p[0] + 20, p[1] + 15), tuple(p), BOY))
        e = ek(k)
        if e is not None:
            iz_id, p = e
            izler.append(Iz(iz_id, (p[0] - 20, p[1] - 15, p[0] + 20, p[1] + 15), tuple(p), BOY))
        ihlaller += motor.guncelle(k / FPS, f"{k}.jpg", izler)
    return ihlaller


def test_yoldan_refuje_giren_arac_yakalanir():
    s = Sahne()
    iki_yonlu_yol(s, n_arac=30)
    adim = 3.0 * BOY / FPS

    def doneren(k):   # üst şeritte gider, x=1500'de aşağı kırıp refüje (y=700) girer
        if k < 300:
            return None
        x = (k - 300) * adim
        return (999, (x, 500.0)) if x < 1500 else (999, (1500.0, min(500 + (x - 1500), 720.0)))

    ihl = [(i.iz_id, i.tur) for i in _oynat_ek(s, _yol_refuj_motoru(), 500, doneren)]
    assert ihl == [(999, "yasak_bolge")]


def test_refujde_bastan_beri_duran_arac_ihlal_degil():
    # "Araç girilemez alan" diye öğrenen model otoparkı da refüj sanıyor: orada duran araç ihlal değil
    s = Sahne()
    iki_yonlu_yol(s, n_arac=30)
    ihl = _oynat_ek(s, _yol_refuj_motoru(), 500, lambda k: (999, (800.0, 700.0)))
    assert ihl == []


def test_akis_ogrenilmeden_refuj_ihlali_yazilmaz():
    s = Sahne()
    s.ekle(1, (0, 700), 3.0, (1, 0), 0)
    motor = IhlalMotoru(akis=AkisHaritasi(), sahne=SahteSahne("refuj"),
                         sahne_kurallari={"refuj": "yasak_bolge"})
    assert s.oynat(motor, 100) == []


def test_trafik_sayimi_kendi_aracini_saymaz():
    from ihlal.akis import AkisAyarlari
    a = AkisHaritasi(AkisAyarlari(olgun_s=0, olgun_arac=0))
    a.hucre, a._ilk_t = 100.0, 0.0
    a.ogren(1, (50, 50), (1, 0), 100, 0.0)
    a.ogren(2, (150, 50), (1, 0), 100, 0.0)
    assert a.trafik((50, 50), 1, 0.0) == 0
    assert a.trafik((50, 50), 1, 0.0, komsu=1) == 1
    assert a.trafik((50, 50), 9, 500.0) == 0   # eski oylar unutulur
