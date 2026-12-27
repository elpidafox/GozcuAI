"""Dilimli tespit: pencereler, koordinat taşıma, kesik kutu atma, tekrar birleştirme."""

import numpy as np

from ihlal.dilimli import dilim_pencereleri, dilimli_tespit


def test_pencereler_kareyi_kaplar_ve_ortusur():
    p = dilim_pencereleri(1080, 1920, 640, 0.2)
    kapsam = np.zeros((1080, 1920), bool)
    for x0, y0, x1, y1 in p:
        assert x1 - x0 == 640 and y1 - y0 == 640
        kapsam[y0:y1, x0:x1] = True
    assert kapsam.all()
    assert len(p) == 4 * 2   # yatayda 4, dikeyde 2 dilim


def test_kucuk_kare_tek_dilim():
    assert dilim_pencereleri(400, 500, 640, 0.2) == [(0, 0, 500, 400)]


class _T:
    def __init__(self, a): self.a = np.array(a, float)
    def cpu(self): return self
    def numpy(self): return self.a
    def __len__(self): return len(self.a)


class _Sonuc:
    def __init__(self, kutular):
        k = np.array(kutular, float).reshape(-1, 4)
        self.boxes = type("B", (), {"xyxy": _T(k), "conf": _T([0.9] * len(k)), "cls": _T([0] * len(k)),
                                    "__len__": lambda s: len(k)})()


def test_dilimli_tespit_koordinatlari_tasir_ve_tekrari_birlestirir():
    kare = np.zeros((1080, 1920, 3), np.uint8)
    nesne = np.array([1000, 300, 1020, 320], float)
    pencereler = dilim_pencereleri(1080, 1920, 640, 0.2)

    class Model:
        def predict(self, girdi, **k):
            if not isinstance(girdi, list):
                return [_Sonuc([])]
            out = []
            # Hangi dilim olduğunu sırayla takip et
            for kir in girdi:
                x0, y0, x1, y1 = pencereler[Model.sayac]
                Model.sayac += 1
                if x0 <= nesne[0] and nesne[2] <= x1 and y0 <= nesne[1] and nesne[3] <= y1:
                    out.append(_Sonuc([nesne - [x0, y0, x0, y0]]))
                else:
                    out.append(_Sonuc([]))
            return out
    Model.sayac = 0

    r = dilimli_tespit(Model(), kare, dilim=640, ortusme=0.2, tam_imgsz=1280, device="cpu", half=False)
    xyxy = r.boxes.xyxy.cpu().numpy()
    assert len(xyxy) == 1                          # birden fazla dilimde bulundu, teke indi
    assert np.allclose(xyxy[0], nesne)             # karenin koordinatına doğru taşındı


def test_dilim_ic_kenarindaki_kesik_kutu_atilir():
    kare = np.zeros((1080, 1920, 3), np.uint8)

    class Model:
        def predict(self, girdi, **k):
            if not isinstance(girdi, list):
                return [_Sonuc([])]
            # Her dilimde sol kenara yapışık (kesik) bir kutu
            return [_Sonuc([[0, 100, 30, 130]]) for _ in girdi]

    r = dilimli_tespit(Model(), kare, dilim=640, ortusme=0.2, tam_imgsz=None, device="cpu", half=False)
    xs = r.boxes.xyxy.cpu().numpy()[:, 0]
    assert (xs == 0).all()                         # yalnızca karenin gerçek sol kenarındakiler kalır
