import hashlib
import http.client
import io
import json
import threading
import time
import zipfile

from arayuz.sunucu import ETIKET_TUR, IHLAL_RE, Is, guvenli_ad, zip_olustur


def test_guvenli_ad():
    assert guvenli_ad("../../Kavşak video (1).MKV") == "Kavsak_video_1.mkv"
    assert guvenli_ad("") == "video.mp4"
    assert guvenli_ad("x.exe;rm") == "x.mp4"
    assert guvenli_ad("sayfa.html") == "sayfa.mp4"      # yüklenen dosya sayfa olarak açılamaz
    assert guvenli_ad("kayit.webm") == "kayit.webm"


def test_ihlal_satiri_ayristirma():
    s = "  [IHLAL] KIRMIZI ISIK    kaynak=isik-kalkis          arac=#4 (arac) kare=000184 t=6.1s"
    m = IHLAL_RE.search(s)
    assert m and ETIKET_TUR[m[1].strip()] == "kirmizi_isik"
    m = IHLAL_RE.search("  [IHLAL] KAZA            kaynak=duran_arac           arac=#0")
    assert ETIKET_TUR[m[1].strip()] == "kaza"


def test_yuzde_asamalara_gore(tmp_path):
    i = Is("a", str(tmp_path), "v.mp4", "v.mp4", {})
    i.asama, i.oran = 1, 0.5
    assert i.yuzde() == 46.0
    i.asama, i.oran = 2, 0.5
    assert i.yuzde() == 96.0
    i.durum = "bitti"
    assert i.yuzde() == 100.0


def test_zip_kareleri_ve_girdiyi_almaz(tmp_path):
    for yol in ("kanit/a.jpg", "kareler/000001.jpg", "girdi/v.mp4", "sonuc.mp4", "ihlaller.csv"):
        p = tmp_path / yol
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    f = io.BytesIO()
    zip_olustur(str(tmp_path), f)
    z = zipfile.ZipFile(f)
    assert set(z.namelist()) == {"kanit/a.jpg", "ihlaller.csv", "ozetler.sha256"}
    assert f"{hashlib.sha256(b'x').hexdigest()}  kanit/a.jpg" in z.read("ozetler.sha256").decode().splitlines()


def test_sira_ve_sirada_durdurma(tmp_path):
    from arayuz import sunucu
    sunucu.ISLER.clear()
    a = Is("a", str(tmp_path), "v.mp4", "v.mp4", {"kamera": "sabit"})
    b = Is("b", str(tmp_path), "v.mp4", "v.mp4", {"kamera": "sabit"})
    b.bas_t = a.bas_t + 1
    sunucu.ISLER.update(a=a, b=b)
    assert b.ozet()["sira"] == 1 and a.ozet()["sira"] == 0
    b.durdur_bas()
    assert b.durum == "durdu"
    b.calistir()                     # sırası gelince durdurulmuş iş çalışmaz
    assert b.durum == "durdu"
    sunucu.ISLER.clear()


def test_is_sil(tmp_path, monkeypatch):
    from arayuz import sunucu
    monkeypatch.setattr(sunucu, "ISLER_KOK", str(tmp_path))
    sunucu.ISLER.clear()
    (tmp_path / "x1" / "klip").mkdir(parents=True)
    (tmp_path / "x1" / "sonuc.json").write_text("{}")
    assert sunucu.is_sil("../x1")[1] == 400          # yol kaçışı yok
    assert sunucu.is_sil("yok")[1] == 404
    i = Is("x1", str(tmp_path / "x1"), "v.mp4", "v.mp4", {})
    sunucu.ISLER["x1"] = i
    assert sunucu.is_sil("x1")[1] == 409             # sıradaki iş silinmez
    i.durum = "bitti"
    assert sunucu.is_sil("x1") == ({"ok": True}, 200)
    assert not (tmp_path / "x1").exists() and "x1" not in sunucu.ISLER


def _sunucu(tmp_path, monkeypatch):
    from http.server import ThreadingHTTPServer
    from arayuz import sunucu
    monkeypatch.setattr(sunucu, "ISLER_KOK", str(tmp_path))
    s = ThreadingHTTPServer(("127.0.0.1", 0), sunucu.Isleyici)
    port = s.server_address[1]
    s.izinli_hostlar = sunucu.izinli_hostlar("127.0.0.1", port)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, port


def _istek(port, yontem, yol, basliklar):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.putrequest(yontem, yol, skip_host=True)
    for k, v in basliklar.items():
        c.putheader(k, v)
    c.putheader("Content-Length", "0")
    c.endheaders()
    kod = c.getresponse().status
    c.close()
    return kod


def test_baska_site_ve_dns_yeniden_baglama_engellenir(tmp_path, monkeypatch):
    s, port = _sunucu(tmp_path, monkeypatch)
    try:
        (tmp_path / "x1").mkdir()
        (tmp_path / "x1" / "sonuc.json").write_text("{}")
        yerel = {"Host": f"127.0.0.1:{port}"}
        assert _istek(port, "GET", "/api/isler", yerel) == 200
        assert _istek(port, "GET", "/api/isler", {"Host": f"localhost:{port}"}) == 200
        assert _istek(port, "GET", "/api/isler", {"Host": f"kotu.example:{port}"}) == 403      # DNS yeniden bağlama
        assert _istek(port, "POST", "/api/sil?is=x1", {**yerel, "Origin": "https://kotu.example"}) == 403   # CSRF
        assert (tmp_path / "x1").exists()
        assert _istek(port, "POST", "/api/sil?is=x1", {**yerel, "Origin": f"http://127.0.0.1:{port}"}) == 200
        assert not (tmp_path / "x1").exists()
    finally:
        s.shutdown()


def test_ayni_adli_videolar_ayri_klasore(tmp_path, monkeypatch):
    from ihlal.hazirlik import yeni_klasor
    k1, d1 = yeni_klasor(str(tmp_path), "video")
    k2, d2 = yeni_klasor(str(tmp_path), "video")
    assert k1 != k2 and d1 != d2


def test_izinli_hostlar():
    from arayuz.sunucu import izinli_hostlar
    assert izinli_hostlar("0.0.0.0", 8765) == set()
    assert izinli_hostlar("127.0.0.1", 8765) == {"127.0.0.1:8765", "localhost:8765"}


def test_diske_sigmayan_yukleme_reddedilir(tmp_path, monkeypatch):
    s, port = _sunucu(tmp_path, monkeypatch)
    try:
        bas = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}", "Content-Length": str(10 ** 15)}
        assert _istek(port, "POST", "/api/analiz?ad=a.mp4", bas) == 507
        assert not any(tmp_path.iterdir())          # klasör açılmadı
    finally:
        s.shutdown()


def test_yarida_kalan_yukleme_temizlenir(tmp_path, monkeypatch):
    import socket
    import arayuz.sunucu as su
    monkeypatch.setattr(su.Isleyici, "timeout", 1)
    s, port = _sunucu(tmp_path, monkeypatch)
    try:
        c = socket.create_connection(("127.0.0.1", port))
        c.sendall((f"POST /api/analiz?ad=a.mp4 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                   f"Origin: http://127.0.0.1:{port}\r\nContent-Length: 1000\r\n\r\n").encode() + b"\0" * 10)
        time.sleep(2.5)                              # veri gelmiyor: sunucu 1 sn sonra vazgeçmeli
        assert not any(tmp_path.iterdir())           # yarım dosya ve klasör silindi
        c.close()
        assert _istek(port, "GET", "/api/saglik", {"Host": f"127.0.0.1:{port}"}) == 200
    finally:
        s.shutdown()


def test_analiz_komutu():
    """Dilimli tespit yalnızca drone'da; kaza, kavga ve plaka biçimi yalnızca sabit kamerada."""
    from ihlal import hazirlik
    komut = lambda **s: hazirlik.analiz_komutu("v.mp4", "c", s, "-ad.mp4")   # noqa: E731
    k = komut(kamera="drone")
    assert not {"--dilim", "--sabit"} & set(k) and "--video-adi=-ad.mp4" in k      # dilimli tespit varsayılan
    k = komut(kamera="drone", dilim=False)
    assert k[k.index("--dilim") + 1] == "0"
    k = komut(kamera="sabit", dilim=True, kaza=False, kavga=False)
    assert "--dilim" not in k and {"--sabit", "--kaza-sinif-kapali", "--duran-arac-kapali", "--kavga-kapali"} <= set(k)
    assert not {"--kavga-kapali", "--arac-kaydi-kapali"} & set(komut(kamera="sabit"))
    assert "--arac-kaydi-kapali" in komut(kamera="sabit", arayuz=False)            # pencereli program


# ---------------------------------------------------------------- saldırı denemeleri ve yeni uçlar

def _al(port, yontem, yol, govde=None, **basliklar):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(yontem, yol, body=govde, headers=basliklar)
    y = c.getresponse()
    veri = y.read()
    c.close()
    return y, veri


def test_dosya_yolu_saldirilari(tmp_path, monkeypatch):
    s, port = _sunucu(tmp_path, monkeypatch)
    bakilan = []
    import arayuz.sunucu as su
    asil = su.os.path.realpath
    monkeypatch.setattr(su.os.path, "realpath", lambda p, **k: bakilan.append(str(p)) or asil(p, **k))
    try:
        (tmp_path / "x1").mkdir()
        for yol in ("/is/%5C%5Csunucu%5Cpaylasim%5Cx.png", "/%5C%5Csunucu%5Cx", "/is/x1/..%5C..%5Csunucu.py", "/is/../sunucu.py",
                    "/is/%2e%2e/sunucu.py", "/is/C:/Windows/win.ini", "/index.html::$DATA", "/is/x1/a%00b"):
            assert _al(port, "GET", yol)[0].status == 403, yol
        assert not any("sunucu" in p and "paylasim" in p for p in bakilan)     # ağ yoluna hiç bakılmadı
        assert _al(port, "GET", "/is/x1/NUL")[0].status == 404
    finally:
        s.shutdown()


def test_baska_sayfadan_goruntu_ve_veri_alinamaz(tmp_path, monkeypatch):
    s, port = _sunucu(tmp_path, monkeypatch)
    try:
        baska = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"}
        assert _al(port, "GET", "/api/isler", **baska)[0].status == 403
        assert _al(port, "GET", "/", **baska)[0].status == 403                       # iframe/img ile
        y, _ = _al(port, "GET", "/", **{"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"})
        assert y.status == 200                                                       # bağlantıya tıklama
        assert "frame-ancestors 'none'" in y.headers["Content-Security-Policy"]
        assert y.headers["Cross-Origin-Resource-Policy"] == "same-origin"
        for koken in ("null", "https://kotu.example"):
            assert _al(port, "POST", "/api/durdur?is=a", **{"Origin": koken})[0].status == 403
    finally:
        s.shutdown()


def test_sayfa_betikleri_csp_ile_calisir(tmp_path, monkeypatch):
    """Sayfadaki ve rapordaki betiklerin özeti başlıktakiyle aynı olmalı; yoksa sayfa çalışmaz."""
    import base64
    import re
    from tests.ortak import KAZA, analiz_kur, rapor_metni
    rapor_metni(analiz_kur(tmp_path / "x1", [KAZA]))
    s, port = _sunucu(tmp_path, monkeypatch)
    try:
        for yol in ("/", "/is/x1/rapor.html"):
            y, veri = _al(port, "GET", yol)
            veri = veri.replace(b"\r\n", b"\n")          # tarayıcı da özetten önce böyle yapar
            betikler = re.findall(rb"<script>(.*?)</script>", veri, re.S)
            assert betikler and len(re.findall(rb"<script", veri)) == len(betikler)
            for b in betikler:
                assert base64.b64encode(hashlib.sha256(b).digest()).decode() in y.headers["Content-Security-Policy"]
            assert not re.search(rb"<[^>]+\son[a-z]+=", veri)          # satır içi olay niteliği CSP'de çalışmaz
    finally:
        s.shutdown()


def test_oynatma_listesi_ve_sayfa_video_diye_yuklenemez(tmp_path, monkeypatch):
    s, port = _sunucu(tmp_path, monkeypatch)
    try:
        for govde in (b"#EXTM3U\nfile:///C:/Windows/win.ini\n", b"ffconcat version 1.0\nfile 'C:/x'", b"<html></html>"):
            y, veri = _al(port, "POST", "/api/analiz?ad=a.mp4", govde)
            assert y.status == 415, veri.decode()
            assert "video değil" in json.loads(veri)["hata"]
        assert not any(tmp_path.iterdir())
    finally:
        s.shutdown()


def test_aralikli_okuma(tmp_path, monkeypatch):
    s, port = _sunucu(tmp_path, monkeypatch)
    try:
        (tmp_path / "x1").mkdir()
        (tmp_path / "x1" / "a.mp4").write_bytes(bytes(range(10)))
        for aralik, kod, beklenen in (("bytes=2-4", 206, b"\2\3\4"), ("bytes=7-", 206, b"\7\x08\x09"), ("bytes=-2", 206, b"\x08\x09"),
                                      ("bytes=0-99", 206, bytes(range(10))), ("bytes=50-", 416, b""), ("bytes=-", 200, bytes(range(10)))):
            y, veri = _al(port, "GET", "/is/x1/a.mp4", Range=aralik)
            assert (y.status, veri) == (kod, beklenen), aralik
        y, veri = _al(port, "HEAD", "/is/x1/a.mp4")
        assert y.headers["Content-Length"] == "10" and veri == b""
    finally:
        s.shutdown()


def test_inceleme_ucu_liste_ve_dogrulama(tmp_path, monkeypatch):
    from tests.ortak import ISIK, KAZA, analiz_kur
    ozet = hashlib.sha256(b"\0video").hexdigest()
    analiz_kur(tmp_path / "x1", [KAZA, ISIK], delil={"dosya": "v.mp4", "sha256": ozet, "boyut": 6, "surum": "1", "ayarlar": [],
                                                    "tarih": "2026-12-27T10:00:00", "modeller": []})
    (tmp_path / "x1" / "girdi").mkdir()
    (tmp_path / "x1" / "girdi" / "v.mp4").write_bytes(b"\0video")
    (tmp_path / "bozuk").mkdir()
    (tmp_path / "bozuk" / "sonuc.json").write_text("[1")
    s, port = _sunucu(tmp_path, monkeypatch)
    try:
        y, veri = _al(port, "POST", "/api/inceleme?is=x1", json.dumps({"islem": "karar", "olay": "1", "karar": "dogru"}))
        assert y.status == 200 and json.loads(veri)["istatistik"]["toplam"]["dogru"] == 1
        assert "Doğru" in (tmp_path / "x1" / "rapor.html").read_text(encoding="utf-8")      # rapor yenilendi
        for govde in ("{", "[]", "[" * 60000, json.dumps({"islem": "karar", "olay": "9", "karar": "dogru"}), "\xff\xfe"):
            assert _al(port, "POST", "/api/inceleme?is=x1", govde.encode("latin-1"))[0].status == 400
        assert _al(port, "POST", "/api/inceleme?is=x1", b" " * 70000)[0].status == 400
        assert _al(port, "GET", "/api/inceleme?is=..")[0].status == 404
        isler = json.loads(_al(port, "GET", "/api/isler")[1])                               # bozuk kayıt listeyi durdurmaz
        assert [i["is"] for i in isler] == ["x1"] and isler[0]["sayilar"] == {"kaza": 1, "kirmizi_isik": 1}
        assert isler[0]["toplam"]["bekleyen"] == 1
        assert json.loads(_al(port, "POST", "/api/dogrula?is=x1")[1])["ayni"] is True
        (tmp_path / "x1" / "girdi" / "v.mp4").write_bytes(b"\0vidEo")
        assert json.loads(_al(port, "POST", "/api/dogrula?is=x1")[1])["ayni"] is False      # tek harf değişti
        assert _al(port, "GET", "/api/zip?is=x1")[0].headers["Content-Type"] == "application/zip"
    finally:
        s.shutdown()


def test_acik_dosyali_analiz_yarim_silinmez(tmp_path, monkeypatch):
    import sys
    import pytest
    if sys.platform != "win32":
        pytest.skip("açık dosya kilidi Windows'a özgü")
    from arayuz import sunucu
    monkeypatch.setattr(sunucu, "ISLER_KOK", str(tmp_path))
    monkeypatch.setattr(sunucu.time, "sleep", lambda s: None)
    (tmp_path / "x1").mkdir()
    (tmp_path / "x1" / "sonuc.json").write_text("{}")
    with open(tmp_path / "x1" / "sonuc.mp4", "wb"):
        assert sunucu.is_sil("x1")[1] == 409
        assert (tmp_path / "x1" / "sonuc.json").exists()
    assert sunucu.is_sil("x1")[1] == 200 and not any(tmp_path.iterdir())


def test_durdurulan_analizin_dosyalari_silinir(tmp_path, monkeypatch):
    """Süreç gerçekten açılır, çalışırken durdurulur; klasör ve yüklenen video kalmaz."""
    import sys
    from arayuz import sunucu
    kod = "import time,sys;print('[ILERLEME] 1/10',flush=True);print('WARNING a',flush=True);print('WARNING a',flush=True);time.sleep(30)"
    monkeypatch.setattr(sunucu, "analiz_komutu", lambda *a: [sys.executable, "-c", kod])
    klasor = tmp_path / "x1"
    klasor.mkdir()
    i = Is("x1", str(klasor), "v.mp4", "v.mp4", {"kamera": "sabit"})
    p = threading.Thread(target=i.calistir)
    p.start()
    for _ in range(100):
        if len(i.satirlar):
            break
        time.sleep(0.1)
    time.sleep(0.3)
    assert i.oran == 0.1 and list(i.satirlar) == ["WARNING a"]       # aynı uyarı bir kez
    i.durdur_bas()
    p.join(10)
    assert i.durum == "durdu" and not klasor.exists()


def test_butun_analizlerin_olaylari(tmp_path, monkeypatch):
    from ihlal.inceleme import uygula
    from tests.ortak import ISIK, KAZA, analiz_kur
    s, port = _sunucu(tmp_path, monkeypatch)
    try:
        for ad, bas in (("a", "2026-12-27T10:00:00"), ("b", "2026-12-28T10:00:00")):
            uygula(analiz_kur(tmp_path / ad, [KAZA, ISIK]), {"islem": "kayit", "kamera_adi": ad, "baslangic": bas})
        d = json.loads(_al(port, "GET", "/api/olaylar")[1])
        assert d["toplam"] == 4 and [o["is"] for o in d["olaylar"]] == ["b", "b", "a", "a"]
        y, govde = _al(port, "GET", "/api/olaylar.csv?tur=kaza&ilk=2026-12-28")
        satir = govde.decode("utf-8-sig").splitlines()
        assert y.status == 200 and "attachment" in y.headers["Content-Disposition"] and len(satir) == 2 and satir[1].startswith("b;")
        assert _al(port, "GET", "/api/olaylar.csv", Origin="http://kotu.example", **{"Sec-Fetch-Site": "cross-site"})[0].status == 403
    finally:
        s.shutdown()
