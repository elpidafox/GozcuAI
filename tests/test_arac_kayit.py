import json
from types import SimpleNamespace

import numpy as np

from ihlal.arac_kayit import AracKaydi, karisanlar


class Okuyucu:
    bicim = None

    def __init__(self, metin="34ABC12"):
        self.metin = metin

    def oku_ham(self, kare, kutu):
        return self.metin, 0.99

    def plakayi_bul(self, kare, kutu):
        return np.full((10, 40, 3), 200, np.uint8), 0.9

    def bicimle(self, m, g):
        return m, g


def iz(no, *kutu):
    return SimpleNamespace(iz_id=no, kutu=kutu)


def test_plaka_akisa_bir_kez_duser_ve_yazilir(tmp_path):
    k = AracKaydi(str(tmp_path), 7.5, Okuyucu())
    kare = np.zeros((400, 800, 3), np.uint8)
    yeni = []
    for n in range(12):
        yeni += k.guncelle(n / 7.5, kare, [iz(1, 100, 100, 300, 250), iz(2, 500, 100, 540, 130)])
    assert yeni == [(1, "34ABC12")]
    veri = json.load(open(k.yaz(), encoding="utf-8"))
    assert len(veri["kareler"]) == 12 and veri["kareler"][0][0] == [1, 125, 250, 375, 625]
    assert veri["araclar"]["1"]["plaka"] == "34ABC12"
    assert (tmp_path / veri["araclar"]["1"]["plaka_foto"]).exists()
    assert "plaka" not in veri["araclar"]["2"]      # küçük araç okunmaz ama tıklanınca fotoğrafı var
    assert (tmp_path / veri["araclar"]["2"]["foto"]).exists()


def test_kazaya_degen_iki_arac_secilir():
    kutular = {1: (100, 100, 200, 160), 2: (195, 110, 290, 170), 3: (120, 10, 180, 50), 4: (600, 0, 700, 60)}
    assert sorted(karisanlar((90, 0, 300, 200), kutular)) == [1, 2]
    assert karisanlar((100, 100, 205, 165), kutular) == [1]      # duran araç: kutu aracın kendisi
    assert karisanlar((400, 300, 500, 400), kutular) == []


def test_olay_kendi_anindaki_kareye_bakar_ve_onceki_sahneye_bakmaz(tmp_path):
    k = AracKaydi(str(tmp_path), 7.5, None)
    kare = np.zeros((400, 800, 3), np.uint8)
    k.guncelle(0.0, kare, [iz(1, 100, 100, 200, 160), iz(2, 195, 110, 290, 170)])
    k.guncelle(5.0, kare, [iz(3, 100, 100, 200, 160)])
    assert sorted(k.olay("kaza", 0.1, 0, (90, 80, 300, 200))) == [1, 2]
    k.sahne_degisti()
    assert k.olay("kaza", 5.1, 0, (90, 80, 300, 200)) == []
    k.guncelle(6.0, kare, [iz(4, 100, 100, 200, 160)])
    assert k.olay("kirmizi_isik", 6.0, 4, (100, 100, 200, 160)) == [4]
    veri = json.load(open(k.yaz(), encoding="utf-8"))
    assert veri["araclar"]["1"]["olay"]["tur"] == "kaza" and "olay" not in veri["araclar"]["3"]
