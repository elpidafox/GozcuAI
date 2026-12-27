"""Görevlinin kararları, eklediği olaylar, istatistik ve delil özeti."""

import hashlib
import json
import os
import threading

import cv2
import numpy as np
import pytest

from ihlal import inceleme as inc
from ihlal.delil import delil_bilgisi
from tests.ortak import ISIK, KAZA, analiz_kur


def test_karar_yazilir_ve_geri_alinir(tmp_path):
    k = analiz_kur(tmp_path, [KAZA])
    inc.uygula(k, {"islem": "kayit", "inceleyen": " A. Y. "})
    d = inc.uygula(k, {"islem": "karar", "olay": 1, "karar": "dogru", "not": "net"})
    assert d["kararlar"]["1"]["karar"] == "dogru" and d["kararlar"]["1"]["inceleyen"] == "A. Y."
    assert inc.oku(k) == d
    assert inc.uygula(k, {"islem": "karar", "olay": "1", "karar": None})["kararlar"] == {}


@pytest.mark.parametrize("istek", [
    None, [], {"islem": "sil"}, {"islem": "karar", "olay": "2", "karar": "dogru"}, {"islem": "karar", "olay": "0", "karar": "dogru"},
    {"islem": "karar", "olay": "../1", "karar": "dogru"}, {"islem": "karar", "olay": "²", "karar": "dogru"},
    {"islem": "karar", "olay": "1", "karar": "belki"}, {"islem": "karar", "olay": "1", "karar": "dogru", "not": 5},
    {"islem": "karar", "olay": "1", "karar": "dogru", "not": "x" * 1001},
    {"islem": "ekle", "tur": "ucak", "t": 1}, {"islem": "ekle", "tur": "kaza", "t": 999}, {"islem": "ekle", "tur": "kaza", "t": -1},
    {"islem": "ekle", "tur": "kaza", "t": float("nan")}, {"islem": "ekle", "tur": "kaza", "t": True}, {"islem": "ekle", "tur": ["kaza"], "t": 1},
    {"islem": "cikar", "olay": "e1"}, {"islem": "kayit", "baslangic": "dün"}, {"islem": "kayit", "kamera_adi": "x" * 121}])
def test_gecersiz_istek_kaydi_bozmaz(tmp_path, istek):
    k = analiz_kur(tmp_path, [KAZA])
    with pytest.raises(inc.GecersizIslem):
        inc.uygula(k, istek)
    assert not os.path.exists(os.path.join(k, "inceleme.json"))


def test_analiz_bitmeden_yalnizca_kayit_bilgisi_girilir(tmp_path):
    inc.uygula(str(tmp_path), {"islem": "kayit", "yer": "Erzurum"})
    with pytest.raises(inc.GecersizIslem):
        inc.uygula(str(tmp_path), {"islem": "karar", "olay": "1", "karar": "dogru"})
    assert inc.oku(str(tmp_path))["kayit"]["yer"] == "Erzurum"


def test_kacan_olay_videodaki_kareyle_eklenir_ve_cikarilir(tmp_path):
    k = analiz_kur(tmp_path, [KAZA])
    (tmp_path / "girdi").mkdir()
    v = cv2.VideoWriter(str(tmp_path / "girdi" / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(30):
        v.write(np.full((120, 160, 3), 8 * i, np.uint8))
    v.release()
    d = inc.uygula(k, {"islem": "ekle", "tur": "kaza", "t": 2.0})
    d = inc.uygula(k, {"islem": "ekle", "tur": "kavga", "t": 1.0})
    assert [e["id"] for e in d["eklenen"]] == ["e2", "e1"]        # zaman sırası
    resim = cv2.imread(str(tmp_path / d["eklenen"][1]["resim"]))
    assert abs(resim.mean() - 160) < 12                            # 2. saniyenin karesi
    d = inc.uygula(k, {"islem": "cikar", "olay": "e1"})
    assert [e["id"] for e in d["eklenen"]] == ["e2"] and not (tmp_path / "kanit" / "eklenen_e1.jpg").exists()


def test_istatistik(tmp_path):
    k = analiz_kur(tmp_path, [KAZA, KAZA, KAZA, ISIK, ISIK])
    for no, karar in (("1", "dogru"), ("2", "yanlis"), ("3", "dogru"), ("4", "emin_degil")):
        inc.uygula(k, {"islem": "karar", "olay": no, "karar": karar})
    d = inc.uygula(k, {"islem": "ekle", "tur": "kaza", "t": 5})
    st = inc.istatistik(inc.json_oku(os.path.join(k, "sonuc.json"))["tespitler"], d)
    kaza, isik = st["turler"]["kaza"], st["turler"]["kirmizi_isik"]
    assert (kaza["dogru"], kaza["yanlis"], kaza["kacan"], kaza["isabet"], kaza["bulma"]) == (2, 1, 1, 66.7, 66.7)
    assert (isik["emin_degil"], isik["bekleyen"], isik["isabet"], isik["bulma"]) == (1, 1, None, None)
    assert st["toplam"]["bulunan"] == 5 and st["toplam"]["kacan"] == 1


def test_ayni_anda_gelen_kararlar_kaybolmaz(tmp_path):
    k = analiz_kur(tmp_path, [KAZA] * 20)
    isler = [threading.Thread(target=inc.uygula, args=(k, {"islem": "karar", "olay": str(i), "karar": "dogru"})) for i in range(1, 21)]
    for i in isler:
        i.start()
    for i in isler:
        i.join()
    assert len(json.load(open(tmp_path / "inceleme.json", encoding="utf-8"))["kararlar"]) == 20


def test_delil_bilgisi(tmp_path):
    v, m = tmp_path / "v.mp4", tmp_path / "a.pt"
    v.write_bytes(b"video")
    m.write_bytes(b"model")
    d = delil_bilgisi(str(v), "Kayıt 1.mp4", [str(m), str(m), "yok.pt"], [("Kamera", "Sabit")], "2026-12-27T10:00:00")
    assert d["sha256"] == hashlib.sha256(b"video").hexdigest() and d["boyut"] == 5 and d["dosya"] == "Kayıt 1.mp4"
    assert [x["ad"] for x in d["modeller"]] == ["a.pt"]
