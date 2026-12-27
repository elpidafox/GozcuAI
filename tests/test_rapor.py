"""sonuc.json, rapor.html ve olaylar.csv."""

import csv
import json
import os

from ihlal import inceleme
from ihlal.rapor import BETIK
from tests.ortak import ISIK, KAZA, analiz_kur, rapor_metni


def test_ihlalsiz_rapor(tmp_path):
    metin = rapor_metni(analiz_kur(tmp_path, [], turler=["kirmizi_isik"]))
    assert "ihlal bulunmadı" in metin and "Kırmızı ışık ihlali" in metin


def test_ihlal_karti_plaka_ve_yakin_goruntu(tmp_path):
    k = analiz_kur(tmp_path, [
        ["yaya_gecit_disi", "yol", 9, "insan", "k2", "70.00", 10, 10, 30, 60, "b.jpg", ""],
        ["kirmizi_isik", "isik-benzetim", 7, "arac", "k1", "12.40", 50, 60, 150, 140, "a.jpg", "34ABC123"]],
        video="<v>.mp4", notlar=["BENZETİM"])
    metin = rapor_metni(k)
    assert "34ABC123" in metin and "Benzetim (gerçek ihlal değil)" in metin and "1:10" in metin
    assert "Not: BENZETİM" in metin
    assert "&lt;v&gt;.mp4" in metin and "<v>" not in metin
    assert os.path.exists(os.path.join(k, "kanit", "yakin_a.jpg"))
    assert metin.count("okunamadı") == 0   # yayada plaka satırı yok, araçta plaka var
    assert [t["t"] for t in inceleme.json_oku(os.path.join(k, "sonuc.json"))["tespitler"]] == [12.4, 70.0]


def test_plaka_okunamadi_yalnizca_plaka_denendiyse(tmp_path):
    satir = [["serit_ihlali", "serit", 3, "arac", "k", "5.00", 10, 10, 60, 60, "c.jpg", ""]]
    assert "okunamadı" in rapor_metni(analiz_kur(tmp_path, satir))
    assert "okunamadı" not in rapor_metni(analiz_kur(tmp_path, satir, plaka_denendi=False))


def test_plaka_bolumu_ve_sonuc_json(tmp_path):
    with open(tmp_path / "plakalar.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["olay", "tur", "olay_zamani_s", "goruntu_zamani_s", "arac_id", "arac_goruntusu",
                    "plaka_goruntusu", "plaka_bulundu", "plaka_tespit_guveni", "plaka_metni", "ocr_guveni"])
        w.writerow(["a", "kaza", "38.5", "40.1", "57", "plaka/a_arac57.jpg", "plaka/a_arac57_plaka.jpg", 1, 0.8, "", 0])
    k = analiz_kur(tmp_path, [["kaza", "duran_arac", 0, "arac", "k1", "38.50", 5, 5, 50, 50, "a.jpg", ""]])
    metin = rapor_metni(k)
    assert "Plaka görüntüleri (1 araç)" in metin and "plaka/a_arac57_plaka.jpg" in metin
    d = json.load(open(tmp_path / "sonuc.json", encoding="utf-8"))
    t = d["tespitler"][0]
    assert t["no"] is None and t["dayanak"].startswith("Akan trafikte")
    assert t["yakin"] == "kanit/yakin_a.jpg" and d["plakalar"][0]["no"] == 57


def test_kaza_ve_kavga_ihlal_sayilmaz(tmp_path):
    metin = rapor_metni(analiz_kur(tmp_path, [
        ["kavga", "siniflandirici", 0, "insan", "k1", "4.00", 10, 10, 50, 50, "a.jpg", ""]], turler=["serit_ihlali", "kavga"]))
    assert "1 kavga bulundu; trafik ihlali yok." in metin
    assert "Kavga (insanlar arasında)" in metin and "Yaya no" not in metin
    assert "Araç no" not in rapor_metni(analiz_kur(tmp_path, [KAZA]))


def test_inceleme_kayit_ve_delil_raporda(tmp_path):
    k = analiz_kur(tmp_path, [KAZA, ISIK], delil={
        "dosya": "v.mp4", "boyut": 1234567, "sha256": "ab" * 32, "surum": "1.1.0", "tarih": "2026-12-27T10:00:00",
        "ayarlar": [["Kamera", "Sabit"]], "modeller": [{"ad": "arac.pt", "sha256": "cd" * 32}]})
    inceleme.uygula(k, {"islem": "kayit", "kamera_adi": "<b>Kavşak 3</b>", "baslangic": "2026-12-01T23:59:50", "inceleyen": "A. Y."})
    inceleme.uygula(k, {"islem": "karar", "olay": "1", "karar": "yanlis", "not": "<script>x</script>"})
    inceleme.uygula(k, {"islem": "ekle", "tur": "kavga", "t": 30, "not": "=1+1"})
    metin = rapor_metni(k)
    assert "&lt;b&gt;Kavşak 3" in metin and metin.count("<script>") == 1 and BETIK in metin
    assert "00:00:02 (videoda 0:12,4)" in metin and "Görevli incelemesi: 1 olay yanlış, 1 olay incelenmedi, 1 olay sonradan eklendi." in metin          # gece yarısını geçen kayıt
    assert "ab" * 32 in metin and "1.234.567 bayt" in metin
    assert "Yanlış" in metin and "Görevli ekledi" in metin
    satirlar = list(csv.reader(open(tmp_path / "olaylar.csv", encoding="utf-8-sig"), delimiter=";"))
    assert [s[4] for s in satirlar[1:]] == ["Program", "Program", "Görevli"]
    assert satirlar[1][5] == "Yanlış" and satirlar[2][3] == "02.12.2026 00:00:02"
    assert satirlar[3][9] == "'=1+1"                   # not, Excel'de formül olarak çalışmaz


def test_eski_analizin_raporu_yazilir(tmp_path):
    """Yeni alanlar (notlar, delil, kare...) eklenmeden önce yapılmış analizler de incelenebilir."""
    k = analiz_kur(tmp_path, [ISIK])
    yol = os.path.join(k, "sonuc.json")
    d = inceleme.json_oku(yol)
    for alan in ("bilgiler", "notlar", "plaka_denendi", "delil"):
        del d[alan]
    del d["tespitler"][0]["kare"]
    inceleme.json_yaz(yol, d)
    assert "34ABC123" in rapor_metni(k)
