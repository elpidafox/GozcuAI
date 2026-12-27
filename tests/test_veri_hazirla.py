"""Hazır veri setinin sınıf eşlemesiyle yeniden yazılması."""

import os

import pytest
import yaml

from egitim.veri_hazirla import hazirla


def sahte_veri_seti(kok, adlar, bolumler=("train", "valid")):
    with open(os.path.join(kok, "data.yaml"), "w") as f:
        yaml.safe_dump({"names": adlar, "train": "../train/images"}, f)
    for b in bolumler:
        os.makedirs(os.path.join(kok, b, "images"))
        os.makedirs(os.path.join(kok, b, "labels"))
        for i in range(2):
            open(os.path.join(kok, b, "images", f"g{i}.jpg"), "wb").write(b"\xff\xd8sahte")
            with open(os.path.join(kok, b, "labels", f"g{i}.txt"), "w") as f:
                # sınıf 0: crosswalk, sınıf 1: car (atılmalı)
                f.write("0 0.1 0.1 0.2 0.1 0.2 0.2\n1 0.5 0.5 0.6 0.5 0.6 0.6\n" if i == 0 else "1 0.3 0.3 0.4 0.3 0.4 0.4\n")


def test_sinif_eslenir_ve_istenmeyen_atilir(tmp_path):
    kaynak, cikti = tmp_path / "k", tmp_path / "c"
    kaynak.mkdir()
    sahte_veri_seti(str(kaynak), ["crosswalk", "car"])
    ist = hazirla(str(kaynak), str(cikti), {"crosswalk": "yaya_gecidi"})

    assert ist["goruntu"] == 4 and ist["etiket"] == 2 and ist["atilan_etiket"] == 4
    assert ist["bos_goruntu"] == 2   # yalnızca "car" içerenler negatif örnek olarak kalır
    veri = yaml.safe_load(open(cikti / "data.yaml"))
    assert veri["names"] == {0: "yaya_gecidi"}
    assert veri["val"] == "valid/images"
    satir = open(cikti / "train" / "labels" / "g0.txt").read().split()
    assert satir[0] == "0" and satir[1:] == ["0.1", "0.1", "0.2", "0.1", "0.2", "0.2"]
    assert open(cikti / "train" / "labels" / "g1.txt").read() == ""


def test_dict_bicimli_names_ve_val_klasoru(tmp_path):
    kaynak, cikti = tmp_path / "k", tmp_path / "c"
    kaynak.mkdir()
    sahte_veri_seti(str(kaynak), {0: "road", 1: "crosswalk"}, bolumler=("train", "val"))
    ist = hazirla(str(kaynak), str(cikti), {"road": "yol"})
    assert ist["bolumler"] == {"train": 2, "valid": 2}
    assert yaml.safe_load(open(cikti / "data.yaml"))["names"] == {0: "yol"}


def test_olmayan_sinif_hata_verir(tmp_path):
    kaynak = tmp_path / "k"
    kaynak.mkdir()
    sahte_veri_seti(str(kaynak), ["crosswalk"])
    with pytest.raises(ValueError, match="olmayan sınıf"):
        hazirla(str(kaynak), str(tmp_path / "c"), {"zebra": "yaya_gecidi"})
