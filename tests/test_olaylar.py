"""Bütün kayıtların olay listesi: satırlar, süzgeç ve CSV."""

import io

from ihlal.inceleme import json_oku, oku, uygula
from ihlal.olaylar import csv_yaz, olay_satirlari, suz
from tests.ortak import ISIK, KAZA, analiz_kur


def _liste(klasor, **ek):
    k = analiz_kur(klasor, [KAZA, ISIK])
    if ek.get("bas"):
        uygula(k, {"islem": "kayit", "kamera_adi": ek["kamera"], "yer": "Giriş", "baslangic": ek["bas"]})
    uygula(k, {"islem": "karar", "olay": 1, "karar": "dogru", "not": "=1+1"})
    uygula(k, {"islem": "ekle", "tur": "kavga", "t": 30.0})
    return [{"is": ek["is_"], "video": "KAPI.mp4", "kamera_adi": ek.get("kamera", ""), "yer": "", **x}
            for x in olay_satirlari(json_oku(f"{k}/sonuc.json"), oku(k))]


def test_satirlar_gercek_saat_ve_karar(tmp_path):
    kaza, isik, eklenen = _liste(tmp_path, is_="a", kamera="Kapı 1", bas="2026-12-27T23:59:50")
    assert (kaza["an"], kaza["karar"], kaza["id"]) == ("2026-12-27T23:59:54.000", "dogru", "1")
    assert (isik["an"][:19], isik["karar"], isik["plaka"]) == ("2026-12-28T00:00:02", "bekleyen", "34ABC123")
    assert (eklenen["id"], eklenen["karar"], eklenen["bulan"]) == ("e1", "eklenen", "Görevli")


def test_suzgec(tmp_path):
    hepsi = _liste(tmp_path / "a", is_="20261227_1", kamera="Kapı 1", bas="2026-12-27T23:59:50") + _liste(tmp_path / "b", is_="20261228_1")
    bul = lambda **s: [(x["is"][-3:-2], x["id"]) for x in suz(hepsi, **s)[0]]   # noqa: E731
    assert bul() == [("7", "e1"), ("7", "2"), ("7", "1"), ("8", "e1"), ("8", "2"), ("8", "1")]     # zamanı bilinenler önce, yeniden eskiye
    assert bul(ilk="2026-12-28") == [("7", "e1"), ("7", "2")] and suz(hepsi, ilk="2026-12-28")[1] == 3   # gece yarısını geçen kayıt
    assert bul(son="2026-12-27") == [("7", "1")]
    assert bul(kamera="Kapı 1", tur="kaza") == [("7", "1")]
    assert bul(karar="bekleyen") == [("7", "2"), ("8", "2")]
    assert len(bul(q="kapı")) == 6 and len(bul(q="KAPI 1")) == 3 and bul(q="34abc") == [("7", "2"), ("8", "2")]


def test_csv_formul_calistirmaz(tmp_path):
    f = io.StringIO()
    csv_yaz(f, _liste(tmp_path, is_="a", kamera="=cmd", bas="2026-12-27T10:00:00"), kayitli=True)
    ilk = f.getvalue().splitlines()[1].split(";")
    assert ilk[:3] == ["'=cmd", "", "KAPI.mp4"] and "'=1+1" in ilk and "27.12.2026 10:00:04" in ilk and "4,00" in ilk
