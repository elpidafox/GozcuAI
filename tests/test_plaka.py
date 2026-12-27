import numpy as np
import torch

from ihlal.plaka import PlakaOkuyucu


class _Kutular:
    def __init__(self, xyxy, conf):
        self.xyxy, self.conf = torch.tensor(xyxy, dtype=torch.float32), torch.tensor(conf)

    def __len__(self):
        return len(self.conf)


class _Model:
    def __init__(self, xyxy, conf):
        self.kutular = _Kutular(xyxy, conf)

    def predict(self, *a, **k):
        return [type("R", (), {"boxes": self.kutular})()]


def _okuyucu(xyxy, conf):
    o = PlakaOkuyucu.__new__(PlakaOkuyucu)
    o.model, o.cihaz, o.conf = _Model(xyxy, conf), "cpu", 0.3
    o.min_plaka_px, o.min_ocr_guven, o.min_en_boy = 14, 0.95, 1.6
    o._kare, o._bulunan, o._okunan = None, {}, {}
    return o


def test_kare_kutu_jant_elenir_plaka_secilir():
    kesit = np.zeros((300, 400, 3), np.uint8)
    # En güvenli kutu kare (jant), ikincisi plaka biçiminde (100x40)
    o = _okuyucu([[10, 10, 110, 110], [150, 200, 250, 240]], [0.9, 0.6])
    p = o.plaka_bul(kesit)[0]
    assert p is not None and p.shape[:2] == (40, 100)


def test_yalniz_jant_varsa_bos():
    o = _okuyucu([[10, 10, 110, 110]], [0.9])
    assert o.plaka_bul(np.zeros((300, 400, 3), np.uint8)) == (None, 0.0)


def test_ayni_karede_ayni_arac_bir_kez_aranir():
    o = _okuyucu([[150, 200, 250, 240]], [0.6])
    cagri = []
    asil = o.model.predict
    o.model.predict = lambda *a, **k: cagri.append(1) or asil(*a, **k)
    kare = np.zeros((600, 800, 3), np.uint8)
    for _ in range(3):
        assert o.plakayi_bul(kare, (100, 100, 500, 500))[1] > 0.5
    assert len(cagri) == 1
    o.plakayi_bul(kare.copy(), (100, 100, 500, 500))       # yeni kare: yeniden aranır
    assert len(cagri) == 2


from ihlal.kurallar import Iz
from ihlal.plaka import PlakaOylayici, plaka_oyla


def test_oylama_tek_karakter_hatasini_duzeltir():
    okumalar = [("5FM3571", 0.93), ("5EM3571", 0.90), ("5FM3571", 0.96)]
    assert plaka_oyla(okumalar) == "5FM3571"


def test_oylama_tek_dusuk_guvenli_okumayi_reddeder():
    assert plaka_oyla([("7DH2168", 0.91), ("", 0.0)]) == ""
    assert plaka_oyla([("7DH2168", 0.97)]) == "7DH2168"


def test_oylama_eksik_karakterli_okumayi_disarida_birakir():
    okumalar = [("KPJ309", 0.92), ("KPJ309", 0.90), ("KPJ39", 0.95)]
    assert plaka_oyla(okumalar) == "KPJ309"


class _SahteOkuyucu:
    min_ocr_guven = 0.95

    def __init__(self, sira):
        self.sira = list(sira)

    def oku_guvenli(self, kare, kutu):
        return self.sira.pop(0) if self.sira else ("", 0.0)


def _iz(i):
    return Iz(iz_id=i, kutu=(0, 0, 10, 10), merkez_ref=(5, 5), boy_ref=14)


def test_oylayici_sonraki_karelerde_okur_ve_kaybolunca_kesinlestirir():
    o = PlakaOylayici(_SahteOkuyucu([("6CS6066", 0.90), ("6CS6066", 0.92)]),
                      aralik_s=0.1, kayip_s=0.5)
    o.baslat(3, None, (0, 0, 10, 10), t=0.0)
    assert o.guncelle(None, [_iz(3)], t=0.2) == {}
    assert o.guncelle(None, [], t=0.5) == {}
    assert o.guncelle(None, [], t=0.8) == {3: "6CS6066"}
    assert o.hepsini_bitir() == {}


from ihlal.plaka import tr_plaka_duzelt


def test_tr_bicim_dogru_plaka_degismez():
    for p in ("34ABC123", "06A1234", "35AB4567", "01ZCA12", "81AB123"):
        assert tr_plaka_duzelt(p) == p


def test_tr_bicim_harf_rakam_karisikligini_duzeltir():
    assert tr_plaka_duzelt("34A8C123") == "34ABC123"   # harf yerinde 8 -> B
    assert tr_plaka_duzelt("3SABC1Z3") == "35ABC123"   # rakam yerinde S -> 5, Z -> 2
    assert tr_plaka_duzelt("O6A1234") == "06A1234"     # il kodunda O -> 0


def test_tr_bicim_uymayan_okumayi_atar():
    assert tr_plaka_duzelt("WD3677A") == ""      # Polonya plakası
    assert tr_plaka_duzelt("99ABC123") == ""     # il kodu 81'den büyük
    assert tr_plaka_duzelt("34AWC123") == ""     # W Türk plakasında yok
    assert tr_plaka_duzelt("34ABCDE1") == ""     # 4-5 harf olmaz
    assert tr_plaka_duzelt("34ABCD12") == "34ABC012"   # D/0 karışıklığı: 3 harf + 3 rakam
