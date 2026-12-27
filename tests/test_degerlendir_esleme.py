"""Gerçek etiketler modelin değil veri setinin sınıf sırasıyla eşlenmeli (hata düzeltmesi)."""

import numpy as np

import egitim.degerlendir as d


class SahteKutular:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = (_T(np.array(v, float)) for v in (xyxy, conf, cls))


class _T:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class SahteSonuc:
    def __init__(self, kutular):
        self.boxes = kutular
        self.orig_shape = (100, 100)


class SahteModel:
    """2 sınıflı model (0: arac, 1: insan); her görüntüde etiketle birebir aynı kutuları bulur."""
    names = {0: "arac", 1: "insan"}

    def predict(self, yol, **_):
        return [SahteSonuc(SahteKutular([[10, 10, 30, 30], [50, 50, 60, 70]], [0.9, 0.8], [0, 1]))]


def test_iki_sinifli_model_on_sinifli_etiketlerle_dogru_olculur(tmp_path):
    (tmp_path / "img").mkdir()
    (tmp_path / "lbl").mkdir()
    (tmp_path / "img" / "a.jpg").write_bytes(b"x")
    # VisDrone sırası: 3 = car (araç), 0 = pedestrian (insan)
    (tmp_path / "lbl" / "a.txt").write_text("3 0.2 0.2 0.2 0.2\n0 0.55 0.6 0.1 0.2\n")
    s = d.iki_sinif_degerlendir(SahteModel(), str(tmp_path / "img"), str(tmp_path / "lbl"), 640, "cpu")
    assert s["siniflar"]["arac"]["nesne"] == 1 and s["siniflar"]["insan"]["nesne"] == 1
    assert s["siniflar"]["arac"]["mAP50"] > 0.99 and s["siniflar"]["insan"]["mAP50"] > 0.99
