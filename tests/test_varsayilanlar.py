"""Komut satırında verilmeyen seçenekler ve bütün araçların listesi (araclar.csv)."""
import argparse
import csv
import os

import calistir
from ihlal.arac_kayit import AracKaydi


def _secenek(**k):
    a = argparse.Namespace(**{**dict(sahne_kapali=False, sahne_modeli=None, sabit=False, dilim=None), **k})
    calistir.varsayilanlari_tamamla(a)
    return a


def test_kamera_turune_gore_varsayilanlar():
    a = _secenek()
    adlar = [os.path.basename(m) for m in a.sahne_modeli]
    assert a.dilim == 640 and adlar[0] == "yaya_gecidi_drone.pt" and {"refuj.pt", "yol.pt"} <= set(adlar)
    a = _secenek(sabit=True)
    assert a.dilim == 0 and [os.path.basename(m) for m in a.sahne_modeli] == ["yaya_gecidi.pt"]


def test_verilen_secenekler_korunur():
    a = _secenek(sahne_modeli=["x.pt"], dilim=0)
    assert a.sahne_modeli == ["x.pt"] and a.dilim == 0
    assert _secenek(sahne_kapali=True).sahne_modeli is None


def test_araclar_csv_ilk_gorulme_sirasiyla(tmp_path):
    k = AracKaydi(str(tmp_path), 7.5, None)
    k.zamanlar = [0.0, 0.13, 0.27, 0.4, 0.53]
    k._csv_yaz({3: {"kare": 2, "plaka": "34ABC123", "plaka_kare": 4, "foto": "arac/3.jpg"},
                1: {"kare": 0, "olay": {"tur": "kaza", "t": 0.5}},
                7: {"kare": 1, "plaka": "WA4869A", "plaka_kare": 1, "bicim_disi": True}})
    with open(tmp_path / "araclar.csv", encoding="utf-8-sig") as f:
        s = list(csv.DictReader(f))
    assert [x["arac_no"] for x in s] == ["1", "7", "3"]
    assert s[2]["plaka"] == "34ABC123" and s[2]["plaka_okunan_an_s"] == "0.53"
    assert s[1]["plaka_bicime_uymuyor"] == "1"
    assert s[0]["plaka"] == "" and s[0]["olay"] == "kaza" and s[0]["olay_zamani_s"] == "0.5"
