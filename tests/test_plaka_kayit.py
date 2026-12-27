import csv
import os
from types import SimpleNamespace as NS

import numpy as np

from ihlal.plaka_kayit import PlakaKayitci, olay_araclari


def _iz(i, k):
    return NS(iz_id=i, kutu=k)


class _Okuyucu:
    """Sahte plaka okuyucu: bul(kesit) -> (plaka, güven), metin sabit."""

    def __init__(self, bul, metin, bicimle=lambda m, g: (m, g)):
        self.bul, self.metin, self.bicimle = bul, metin, bicimle

    def plakayi_bul(self, kare, kutu):
        x1, y1, x2, y2 = kutu
        return self.bul(kare[y1:y2, x1:x2])

    def oku_ham(self, kare, kutu):
        return self.metin, 0.97


def _kare(desen=True):
    rng = np.random.default_rng(0)
    return (rng.integers(0, 255, (480, 640, 3)) if desen else np.full((480, 640, 3), 128)).astype(np.uint8)


def test_olay_araclari():
    izler = [_iz(1, (0, 0, 50, 50)), _iz(2, (100, 100, 200, 180)), _iz(3, (400, 400, 420, 420))]
    assert olay_araclari("kirmizi_isik", 2, (0, 0, 1, 1), izler, 3) == [2]
    # kaza bölgesi: içindeki araçlar büyükten küçüğe
    assert olay_araclari("kaza", 0, (0, 0, 250, 250), izler, 3) == [2, 1]
    # duran araç: kutu tek araçla örtüşüyor
    assert olay_araclari("kaza", 0, (102, 101, 199, 181), izler, 3) == [2]
    assert olay_araclari("kaza", 0, (600, 0, 640, 20), izler, 3) == []


def test_en_iyi_kare_plakali(tmp_path):
    cagri = []

    def plaka_bul(kesit):
        cagri.append(kesit.shape)
        # yalnızca ikinci karede plaka bulunur
        return (kesit[:10, :40], 0.9) if len(cagri) == 2 else (None, 0.0)

    k = PlakaKayitci(str(tmp_path), _Okuyucu(plaka_bul, "34ABC123"))
    izler = [_iz(5, (100, 100, 300, 250))]
    k.olay("kirmizi_isik_x", "kirmizi_isik", 1.0, 5, (100, 100, 300, 250), izler)
    biten = []
    for i in range(20):
        t = 1.0 + 0.25 * i
        biten += k.guncelle(t, _kare(), izler)
    assert len(biten) == 1
    b = biten[0]
    assert b["plaka_bulundu"] == 1 and b["plaka_metni"] == "34ABC123" and b["goruntu_zamani_s"] == 1.25
    assert os.path.exists(tmp_path / b["arac_goruntusu"]) and os.path.exists(tmp_path / b["plaka_goruntusu"])
    with open(tmp_path / "plakalar.csv", encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 1


def test_plaka_modeli_yoksa_arac_fotografi(tmp_path):
    k = PlakaKayitci(str(tmp_path))
    izler = [_iz(7, (10, 10, 110, 90))]
    k.olay("kaza_y", "kaza", 0.0, 7, (10, 10, 110, 90), izler)
    k.guncelle(0.0, _kare(), izler)
    # araç kayboldu: 1 sn sonra kapanır
    biten = k.guncelle(1.5, _kare(), [])
    assert len(biten) == 1 and biten[0]["plaka_goruntusu"] == "" and biten[0]["plaka_bulundu"] == 0
    assert os.path.exists(tmp_path / biten[0]["arac_goruntusu"])


def test_bicim_disi_okuma_saklanir(tmp_path):
    from ihlal.plaka import tr_plaka_duzelt

    def bicimle(m, g):
        m = tr_plaka_duzelt(m)
        return (m, g) if m else ("", 0.0)

    k = PlakaKayitci(str(tmp_path), _Okuyucu(lambda kesit: (kesit[:10, :40], 0.9), "WPNMR87", bicimle))
    izler = [_iz(4, (100, 100, 300, 250))]
    k.olay("kaza_x", "kaza", 0.0, 4, (100, 100, 300, 250), izler)
    biten = []
    for i in range(20):
        biten += k.guncelle(0.25 * i, _kare(), izler)
    assert biten[0]["plaka_metni"] == "" and biten[0]["bicim_disi_metin"] == "WPNMR87"
