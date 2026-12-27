"""VisDrone -> arac/insan veri kopyası: sınıf birleştirme, atma, hardlink."""

import os

import yaml

from egitim.ikili_veri import olustur


def test_siniflar_birlesir_ve_goruntu_baglanir(tmp_path):
    k = tmp_path / "VisDrone"
    for b in ("train", "val"):
        (k / "images" / b).mkdir(parents=True)
        (k / "labels" / b).mkdir(parents=True)
        (k / "images" / b / "a.jpg").write_bytes(b"goruntu")
        # 0 pedestrian, 1 people, 2 bicycle (atılır), 3 car, 4 van, 6 tricycle (atılır), 9 motor
        (k / "labels" / b / "a.txt").write_text(
            "0 .1 .1 .1 .1\n1 .2 .2 .1 .1\n2 .3 .3 .1 .1\n3 .4 .4 .1 .1\n"
            "4 .5 .5 .1 .1\n6 .6 .6 .1 .1\n9 .7 .7 .1 .1\n")
    h = tmp_path / "VisDrone_ikili"
    ist = olustur(str(k), str(h))

    assert ist["train"] == {"goruntu": 1, "etiket": 5, "atilan": 2}
    siniflar = [int(s.split()[0]) for s in (h / "labels" / "train" / "a.txt").read_text().splitlines()]
    assert siniflar == [1, 1, 0, 0, 0]          # insan, insan, arac(car), arac(van), arac(motor)
    assert yaml.safe_load((h / "data.yaml").read_text())["names"] == {0: "arac", 1: "insan"}
    # Görüntü kopyalanmadı, aynı dosyaya bağlandı (hardlink)
    assert os.path.samefile(k / "images" / "train" / "a.jpg", h / "images" / "train" / "a.jpg")
