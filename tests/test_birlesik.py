import numpy as np

from ihlal.birlesik import birlestir, parcalari_ele
from ihlal.cikarim import kutulu_sonuc


def _sonuc(kutular, guvenler, siniflar):
    return kutulu_sonuc((720, 1280), np.array(kutular, np.float32).reshape(-1, 4), np.array(guvenler, np.float32),
                        np.array(siniflar, np.float32))


def test_ayni_arac_iki_modelde_tek_kutu():
    a = _sonuc([[100, 100, 200, 200]], [0.4], [0])           # MOBESE: 0 = arac
    b = _sonuc([[102, 101, 201, 199]], [0.9], [2])           # COCO: 2 = car
    r = birlestir([a, b], [{0: "arac", 1: "insan"}, {2: "arac", 0: "insan"}])
    assert len(r.boxes) == 1
    assert abs(float(r.boxes.conf.cpu().numpy()[0]) - 0.9) < 1e-6
    assert int(r.boxes.cls.cpu().numpy()[0]) == 0


def test_yalnizca_bir_modelin_buldugu_arac_korunur():
    a = _sonuc([[100, 100, 200, 200]], [0.8], [0])
    b = _sonuc([[600, 300, 700, 380]], [0.7], [7])           # truck
    r = birlestir([a, b], [{0: "arac"}, {7: "arac"}])
    assert len(r.boxes) == 2


def test_sinif_numaralari_ortaklasir():
    a = _sonuc([[10, 10, 40, 100]], [0.9], [1])              # MOBESE insan
    b = _sonuc([[500, 10, 530, 100]], [0.9], [0])            # COCO person
    r = birlestir([a, b], [{0: "arac", 1: "insan"}, {2: "arac", 0: "insan"}])
    assert sorted(r.boxes.cls.cpu().numpy().tolist()) == [1.0, 1.0]


def test_haritada_olmayan_sinif_atilir():
    b = _sonuc([[10, 10, 40, 100]], [0.9], [9])              # trafik lambası
    r = birlestir([b], [{2: "arac"}])
    assert len(r.boxes) == 0


def test_buyuk_aracin_parcasi_elenir():
    xyxy = np.array([[0, 0, 800, 400], [100, 50, 400, 380]], np.float32)
    tut = parcalari_ele(xyxy, np.array([0.9, 0.3]), np.array([0, 0]))
    assert tut.tolist() == [True, False]


def test_guvenli_ic_kutu_elenmez():
    # Otobüsün önündeki araba: kutusu otobüsün içinde ama kendi güveni yüksek
    xyxy = np.array([[0, 0, 800, 400], [100, 200, 300, 380]], np.float32)
    tut = parcalari_ele(xyxy, np.array([0.9, 0.7]), np.array([0, 0]))
    assert tut.tolist() == [True, True]


def test_farkli_sinif_parca_sayilmaz():
    xyxy = np.array([[0, 0, 800, 400], [100, 50, 150, 200]], np.float32)
    tut = parcalari_ele(xyxy, np.array([0.9, 0.3]), np.array([0, 1]))
    assert tut.tolist() == [True, True]


def test_cakisan_etiket_atlanir_ihlalli_her_zaman_yazilir():
    from ihlal.cizim import _etiket_kutusu
    img = np.zeros((200, 400, 3), np.uint8)
    dolu = []
    assert _etiket_kutusu(img, ["#1 arac 0.90"], 50, 100, (255, 0, 0), dolu=dolu, zorla=False)
    assert not _etiket_kutusu(img, ["#2 arac 0.80"], 60, 102, (255, 0, 0), dolu=dolu, zorla=False)
    assert _etiket_kutusu(img, ["#3 arac 0.80"], 60, 102, (0, 0, 255), dolu=dolu, zorla=True)
    assert len(dolu) == 2


def test_sahne_cizimi_yalnizca_maskeyi_boyar():
    from ihlal.sahne import SAHNE_RENKLERI, SahneModeli
    s = SahneModeli.__new__(SahneModeli)
    s.adlar = {0: "yaya_gecidi"}
    s.olcek = 2.0
    s._M = np.eye(3)
    s._etiket = np.full((50, 100), 255, np.uint8)
    s._etiket[10:20, 30:60] = 0
    img = np.full((100, 200, 3), 100, np.uint8)
    s.ciz(img, np.eye(3), saydamlik=0.5)
    beklenen = [(100 + c) // 2 for c in SAHNE_RENKLERI["yaya_gecidi"]]
    assert all(abs(int(a) - b) <= 1 for a, b in zip(img[30, 80], beklenen))   # maskenin içi
    assert img[5, 5].tolist() == [100, 100, 100]                               # dışı değişmez
    assert img[90, 190].tolist() == [100, 100, 100]
