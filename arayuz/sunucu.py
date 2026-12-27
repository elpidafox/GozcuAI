"""
GözcüAI web arayüzü sunucusu (yalnızca Python standart kütüphanesi + projenin kendi modülleri).

  python arayuz/sunucu.py [--port 8765] [--tarayici-acma]

Tarayıcıda http://127.0.0.1:8765 açılır: video yüklenir, calistir.py çalışır (gozcu.py ile aynı ayarlar,
ihlal/hazirlik.py), ilerleme ve sonuçlar sayfada gösterilir. İşler cikti/arayuz/<zaman>_<ad>/ altında durur.

API
  GET  /api/saglik                      {"ok", "ffmpeg", "surum", "turler": {tür: {ad, renk}}}
  POST /api/analiz?ad=&kamera=&kaza=&kavga=&video=&tr=&dilim=   gövde: video dosyasının kendisi -> {"is": id}
  GET  /api/durum?is=id                 durum, aşama (1 analiz, 2 rapor), yüzde, kalan_s, canlı sayaçlar
  GET  /api/aktif                       süren ve sıradaki işler
  GET  /api/isler                       biten işlerin özeti (olay sayıları, kamera, inceleme durumu)
  GET  /api/olaylar?tur=&karar=&kamera=&ilk=&son=&q=    bütün analizlerin olayları (ihlal/olaylar.py suz)
  GET  /api/olaylar.csv?...             aynı süzgeçle Excel listesi
  GET  /api/inceleme?is=id              görevlinin incelemesi ve istatistik
  GET  /api/zip?is=id                   kanıtlar (görüntüler, klipler, plakalar, CSV, rapor, SHA-256 listesi)
  POST /api/inceleme?is=id              gövde: JSON, tek değişiklik (ihlal/inceleme.py uygula)
  POST /api/dogrula?is=id               videonun SHA-256 özetini yeniden hesaplayıp kayıttakiyle karşılaştırır
  POST /api/durdur?is=id, /api/sil?is=id
  GET  /is/<id>/<yol>                   iş klasöründeki dosyalar (video için Range destekli)

Güvenlik: yalnızca bu bilgisayardan ve yalnızca kendi sayfasından gelen istekler yanıtlanır (Isleyici._izinli).
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import io
import ipaddress
import json
import mimetypes
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIK = os.path.join(KOK, "arayuz", "static")
ISLER_KOK = os.environ.get("GOZCU_SONUC") or os.path.join(KOK, "cikti", "arayuz")   # exe: kullanıcı klasörü
sys.path.insert(0, KOK)

from ihlal import inceleme as inc  # noqa: E402
from ihlal.delil import SURUM, dosya_ozeti  # noqa: E402
from ihlal.hazirlik import PENCERESIZ, AnalizSureci, analiz_komutu, yeni_klasor  # noqa: E402
from ihlal.kaynak import VIDEO_UZANTILARI  # noqa: E402
from ihlal.olaylar import csv_yaz, olay_satirlari, suz  # noqa: E402
from ihlal.rapor import BETIK, rapor_yaz  # noqa: E402
from ihlal.turler import ETIKETLER, TURLER  # noqa: E402

ETIKET_TUR = {v: k for k, v in ETIKETLER.items()}          # "KAZA" -> "kaza"
IHLAL_RE = re.compile(r"\[IHLAL\]\s+(.+?)\s{2,}kaynak=")
PLAKA_RE = re.compile(r"\[ARAC-PLAKA\] arac=#\d+ t=([\d.]+)s plaka=(\S+)")
KIMLIK_RE = re.compile(r"[0-9A-Za-z_-]{1,80}")
PAY = {1: (0.0, 92.0), 2: (92.0, 100.0)}     # aşamaların toplam ilerlemedeki payı
BOS_YER_PAYI = 2 * 1024 ** 3        # yükleme sonrası diskte en az 2 GB kalsın (analiz çıktıları için)
ZAMAN_ASIMI = 60                    # saniye; bu kadar süre veri akmayan bağlantı kapatılır
EN_COK_JSON = 64 * 1024
EN_COK_OLAY = 500                   # Olaylar ekranında bir kerede gösterilen; CSV'de sınır yok
KOPMA = (ConnectionError, TimeoutError)
ISLER: dict[str, "Is"] = {}
SIRA: "queue.Queue[Is]" = queue.Queue()    # aynı anda tek analiz (ekran kartı belleği); geliş sırasıyla


def guvenli_ad(ad: str) -> str:
    kok, uz = os.path.splitext(os.path.basename(ad or "video.mp4"))
    kok = kok.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))
    kok = re.sub(r"[^0-9A-Za-z_-]+", "_", kok).strip("_")[:40] or "video"
    uz = uz.lower() if uz.lower() in VIDEO_UZANTILARI else ".mp4"   # .html vb. yüklenip sayfa olarak açılmasın
    return kok + uz


def video_mu(bas: bytes) -> bool:
    """Dosyanın ilk baytlarına göre video olabilir mi? Bütün video biçimleri ikilidir; düz metin olan (web sayfası
    ya da ffmpeg'e bilgisayardaki başka dosyaları okutabilen oynatma listesi) kabul edilmez."""
    return bool(bas) and any(b < 9 or 13 < b < 32 for b in bas)


def is_klasoru(kimlik: str | None) -> str | None:
    """Geçerli ve var olan analizin klasörü, yoksa None."""
    if not KIMLIK_RE.fullmatch(kimlik or ""):
        return None
    klasor = os.path.join(ISLER_KOK, kimlik)
    return klasor if os.path.isdir(klasor) else None


# ---------------------------------------------------------------- ffmpeg

def ffmpeg_yolu() -> str | None:
    yol = shutil.which("ffmpeg")
    if yol:
        return yol
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:   # kurulu değilse videolar mp4v kalır (tarayıcı oynatamayabilir)
        return None


def _ffmpeg(*arg: str, sure: int = 3600) -> subprocess.CompletedProcess:
    return subprocess.run([ffmpeg_yolu(), "-hide_banner", "-nostdin", *arg], capture_output=True,
                          creationflags=PENCERESIZ, timeout=sure)


def ses_var(yol: str) -> bool:
    return bool(ffmpeg_yolu()) and os.path.exists(yol) and b"Audio:" in _ffmpeg("-i", yol, sure=60).stderr


def h264e_cevir(yol: str, ses: str | None = None) -> bool:
    """OpenCV'nin mp4v çıktısını tarayıcıların oynattığı H.264'e çevirir (yerinde).
    ses: sesi alınacak özgün video (OpenCV ses yazmaz); yoksa çıktı sessizdir."""
    if not ffmpeg_yolu() or not os.path.exists(yol):
        return False
    gecici = yol[:-4] + ".h264.mp4"
    ses_secenek = (["-i", ses, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k"] if ses else ["-an"])
    try:
        r = _ffmpeg("-y", "-loglevel", "error", "-i", yol, *ses_secenek, "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", gecici)
        if r.returncode == 0 and os.path.exists(gecici):
            os.replace(gecici, yol)
            return True
    except subprocess.TimeoutExpired:
        pass
    if os.path.exists(gecici):
        os.remove(gecici)
    return False


# ---------------------------------------------------------------- işler

class Is:
    def __init__(self, kimlik: str, klasor: str, video: str, ad: str, secenek: dict):
        self.id, self.klasor, self.video, self.ad, self.secenek = kimlik, klasor, video, ad, secenek
        self.durum = "sirada"           # sirada | suruyor | bitti | hata | durdu
        self.asama = 1                  # 0 yükleme (tarayıcıda), 1 analiz, 2 rapor
        self.kare = 0                   # incelenen kare sayısı
        self.oran = 0.0                 # aşama içindeki ilerleme 0-1
        self.bas_t = time.time()
        self.ilk: tuple[float, float] | None = None      # ilk ilerleme satırının (anı, oranı)
        self.canli: collections.Counter = collections.Counter()
        self.satirlar: collections.deque = collections.deque(maxlen=300)
        self.plakalar: collections.deque = collections.deque(maxlen=12)   # analiz sürerken akan plakalar
        self.surec = AnalizSureci()
        self.hata = ""

    # --- durum ---
    def suruyor(self) -> bool:
        return self.durum in ("sirada", "suruyor")

    def yuzde(self) -> float:
        a, b = PAY[self.asama]
        return 100.0 if self.durum == "bitti" else a + (b - a) * min(1.0, self.oran)

    def kalan_s(self) -> float | None:
        """İlk ilerleme satırından beri geçen süreye göre: model yükleme süresi hıza katılmaz."""
        if self.asama != 1 or not self.ilk or self.oran - self.ilk[1] < 0.03:
            return None
        gecen = time.time() - self.ilk[0]
        return gecen * (1 - self.oran) / (self.oran - self.ilk[1]) + 10   # + rapor ve video çevirme

    def ozet(self) -> dict:
        sira = sum(1 for i in list(ISLER.values()) if i.suruyor() and i.bas_t < self.bas_t)
        canli = self.durum == "suruyor" and self.asama == 1 and self.kare
        return {"sira": sira if self.durum == "sirada" else 0, "is": self.id, "ad": self.ad,
                "kamera": self.secenek["kamera"], "durum": self.durum, "asama": self.asama,
                "yuzde": round(self.yuzde(), 1), "kalan_s": self.kalan_s(), "canli": dict(self.canli),
                "plakalar": list(self.plakalar),
                "goruntu": f"/is/{self.id}/canli.jpg?kare={self.kare}" if canli else None,
                "hata": self.hata, "son": list(self.satirlar)[-8:]}

    # --- iş ---
    def calistir(self):
        if not self.surec.durdur.is_set():
            self.durum = "suruyor"
            try:
                self._calistir()
            except Exception as e:   # sunucu açık kalsın, hata sayfada görünsün
                self._hata(str(e))
        if self.surec.durdur.is_set():      # yarım kalan çıktının ve yüklenen kopyanın kullanımı yok
            self.durum = "durdu"
            shutil.rmtree(self.klasor, ignore_errors=True)

    def _hata(self, metin: str):
        self.durum, self.hata = "hata", metin
        self.satirlar.append(f"[HATA] {metin}")

    def _satir(self, satir: str):
        m = IHLAL_RE.search(satir)
        if m and m[1].strip() in ETIKET_TUR:
            self.canli[ETIKET_TUR[m[1].strip()]] += 1
        m = PLAKA_RE.search(satir)
        if m:
            self.plakalar.append({"t": float(m[1]), "plaka": m[2]})
        else:
            self.satirlar.append(satir)

    def _ilerledi(self, kare: int, toplam: int | None):
        self.kare, self.oran = kare, kare / toplam if toplam else 0.0
        self.ilk = self.ilk or (time.time(), self.oran)

    def _calistir(self):
        kod = self.surec.calistir(analiz_komutu(self.video, self.klasor, self.secenek, self.ad), self._satir, self._ilerledi)
        if self.surec.durdur.is_set():
            return
        if kod != 0:
            self._hata(f"Analiz hata ile bitti (kod {kod})")
            return
        self.asama, self.oran = 2, 0.0
        self._videolari_cevir()
        if not self.surec.durdur.is_set():
            self.durum = "bitti"

    def _videolari_cevir(self):
        tam = [os.path.join(self.klasor, ad) for ad in ("temiz.mp4", "sonuc.mp4")]
        kd = os.path.join(self.klasor, "klip")
        klipler = [os.path.join(kd, f) for f in sorted(os.listdir(kd)) if f.endswith(".mp4")] if os.path.isdir(kd) else []
        sesli = ses_var(self.video)
        for i, v in enumerate(tam + klipler):
            if self.surec.durdur.is_set():
                return
            # klipler kısa ve sessiz; sesi çözülemeyen video sessiz de olsa oynasın
            if not (sesli and v in tam and h264e_cevir(v, self.video)):
                h264e_cevir(v)
            self.oran = (i + 1) / len(tam + klipler)
        yol = os.path.join(self.klasor, "sonuc.json")
        inc.json_yaz(yol, {**inc.json_oku(yol), "ses": ses_var(tam[0])})

    def durdur_bas(self):
        if self.suruyor():
            self.surec.dur()
            if self.durum == "sirada":
                self.durum = "durdu"


def isci():
    """Sıradaki analizleri birer birer çalıştırır."""
    while True:
        SIRA.get().calistir()


def yarim_kalanlari_temizle():
    """Program analiz sırasında kapandıysa klasörde eski sürümün ayırdığı kareler kalmış olabilir (GB'larca). Bir günden
    eski, sonucu olmayan analizlerin yalnızca bu geçici kareleri silinir."""
    for ad in os.listdir(ISLER_KOK):
        klasor = os.path.join(ISLER_KOK, ad)
        kareler = os.path.join(klasor, "kareler")
        if (os.path.isdir(kareler) and not os.path.exists(os.path.join(klasor, "sonuc.json"))
                and time.time() - os.path.getmtime(kareler) > 86400):
            shutil.rmtree(kareler, ignore_errors=True)


_OZET_BELLEGI: dict[str, tuple] = {}      # iş -> (dosya zamanları, özet, olaylar)


def _is_ozeti(kimlik: str) -> tuple[dict, list[dict]] | None:
    """Analizin liste özeti ve olayları; dosyalar değişmedikçe yeniden okunmaz."""
    klasor = os.path.join(ISLER_KOK, kimlik)
    zaman = tuple(os.stat(y).st_mtime_ns if os.path.exists(y) else 0
                  for y in (os.path.join(klasor, "sonuc.json"), os.path.join(klasor, "inceleme.json")))
    if not zaman[0]:
        return None
    if _OZET_BELLEGI.get(kimlik, (None,))[0] != zaman:
        s, d = inc.json_oku(os.path.join(klasor, "sonuc.json")), inc.oku(klasor)
        st = inc.istatistik(s["tespitler"], d)
        _OZET_BELLEGI[kimlik] = (zaman, {
            "is": kimlik, "video": s.get("video"), "kamera": s.get("kamera"), "sure_s": s.get("sure_s"),
            "islem_s": s.get("islem_s"), "sayilar": {t: n["bulunan"] for t, n in st["turler"].items() if n["bulunan"]},
            "toplam": st["toplam"], "kayit": d["kayit"]},
            [{"is": kimlik, "video": s.get("video") or "", "kamera_adi": d["kayit"].get("kamera_adi") or "",
              "yer": d["kayit"].get("yer") or "", **x} for x in olay_satirlari(s, d)])
    return _OZET_BELLEGI[kimlik][1:]


def _bitenler() -> list[tuple[dict, list[dict]]]:
    """Biten analizler, yeniden eskiye: (özet, olaylar)."""
    sonuc = []
    for ad in sorted(os.listdir(ISLER_KOK), reverse=True) if os.path.isdir(ISLER_KOK) else []:
        i = ISLER.get(ad)
        if i and i.suruyor():
            continue
        try:
            o = _is_ozeti(ad)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):     # bozuk kayıt listeyi durdurmasın
            continue
        if o:
            sonuc.append(o)
    return sonuc


def biten_isler() -> list[dict]:
    return [ozet for ozet, _ in _bitenler()]


def butun_olaylar(q: dict) -> tuple[list[dict], int]:
    """Süzgece uyan olaylar ve zamanı bilinmediği için tarih süzgecine giremeyenlerin sayısı."""
    return suz([x for _, olaylar in _bitenler() for x in olaylar],
               **{k: q.get(k, "") for k in ("tur", "karar", "kamera", "ilk", "son", "q")})


def is_sil(kimlik: str) -> tuple[dict, int]:
    """Biten bir analizin klasörünü siler; süren ya da sıradaki iş silinmez."""
    if not KIMLIK_RE.fullmatch(kimlik or ""):
        return {"hata": "geçersiz analiz"}, 400
    klasor = is_klasoru(kimlik)
    if not klasor:
        return {"hata": "analiz bulunamadı"}, 404
    i = ISLER.get(kimlik)
    if i and i.suruyor():
        return {"hata": "analiz sürüyor; önce durdurun"}, 409
    # Önce adı değişir: dosyalarından biri açıksa Windows izin vermez ve hiçbir şey yarım silinmez
    cop = os.path.join(ISLER_KOK, f".silinen_{kimlik}")
    for _ in range(10):
        try:
            os.rename(klasor, cop)
            break
        except OSError:
            time.sleep(0.2)
    else:
        return {"hata": "Analizin dosyalarından biri açık. Kapatıp yeniden deneyin."}, 409
    shutil.rmtree(cop, ignore_errors=True)
    ISLER.pop(kimlik, None)
    _OZET_BELLEGI.pop(kimlik, None)
    return {"ok": True}, 200


def inceleme_durumu(klasor: str, istek=None) -> dict:
    """istek verilirse uygulanır ve rapor yenilenir (analiz sürüyorsa raporu analiz kendisi yazar)."""
    d = inc.uygula(klasor, istek) if istek is not None else inc.oku(klasor)
    if not os.path.exists(os.path.join(klasor, "sonuc.json")):
        return {"inceleme": d, "istatistik": None}
    if istek is not None:
        rapor_yaz(klasor)
    return {"inceleme": d, "istatistik": inc.istatistik(inc.json_oku(os.path.join(klasor, "sonuc.json"))["tespitler"], d)}


def video_dogrula(klasor: str) -> tuple[dict, int]:
    sonuc = os.path.join(klasor, "sonuc.json")
    kayitli = ((inc.json_oku(sonuc) if os.path.exists(sonuc) else {}).get("delil") or {}).get("sha256")
    girdi = os.path.join(klasor, "girdi")
    dosyalar = os.listdir(girdi) if os.path.isdir(girdi) else []
    if not kayitli or not dosyalar:
        return {"hata": "Bu analizde kayıtlı özet yok."}, 404
    simdi = dosya_ozeti(os.path.join(girdi, dosyalar[0]))
    return {"ayni": simdi == kayitli, "sha256": simdi}, 200


def zip_olustur(klasor: str, f) -> None:
    """Kanıtları f dosyasına ziplenmiş yazar; içindeki ozetler.sha256 her dosyanın SHA-256 özetidir."""
    ozetler = []
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        for kok, dizinler, dosyalar in os.walk(klasor):
            dizinler[:] = sorted(d for d in dizinler if d not in ("kareler", "girdi"))
            for d in sorted(dosyalar):
                # videolar büyük, sayfadan ayrıca indirilir
                if d in ("sonuc.mp4", "temiz.mp4", "araclar.json", "canli.jpg") or d.endswith(".tmp"):
                    continue
                tam = os.path.join(kok, d)
                ad = os.path.relpath(tam, klasor).replace(os.sep, "/")
                ozetler.append(f"{dosya_ozeti(tam)}  {ad}\n")
                z.write(tam, ad)
        z.writestr("ozetler.sha256", "".join(ozetler))


# ---------------------------------------------------------------- HTTP

def izinli_hostlar(adres: str, port: int) -> set[str]:
    """Boş küme: ağa açık dinleme (--adres 0.0.0.0); Host başlığı o zaman ağ adresi olabilir (bkz. _izinli)."""
    if adres in ("", "0.0.0.0", "::"):
        return set()
    adlar = {adres, "127.0.0.1", "localhost"} if adres in ("127.0.0.1", "localhost") else {adres}
    return {f"{a}:{port}".lower() for a in adlar}


def _ip_ya_da_bu_bilgisayar(host: str) -> bool:
    ad = urllib.parse.urlsplit("//" + host).hostname or ""
    if ad in ("localhost", socket.gethostname().lower()):
        return True
    try:
        ipaddress.ip_address(ad)
        return True
    except ValueError:
        return False


def _betik_ozeti(betik: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(betik.encode("utf-8")).digest()).decode() + "'"


def _csp(betikler: list[str]) -> str:
    """Sayfada yalnızca programın kendi betikleri çalışır: dosya adından ya da nottan sayfaya sızan kod çalışmaz,
    sayfa dışarıya bağlanamaz."""
    return ("default-src 'none'; script-src " + (" ".join(map(_betik_ozeti, betikler)) or "'none'")
            + "; style-src 'unsafe-inline'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; "
              "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class Isleyici(BaseHTTPRequestHandler):
    server_version = "GozcuAI"
    sys_version = ""
    timeout = ZAMAN_ASIMI

    def log_message(self, fmt, *args):   # her istek için satır basma
        pass

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except KOPMA:      # tarayıcı videoda ileri sarınca ya da sayfa kapanınca bağlantıyı keser
            self.close_connection = True

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    # --- yardımcılar ---
    def _basliklar(self, kod: int, **b):
        self.send_response(kod)
        for ad, deger in b.items():
            self.send_header(ad.replace("_", "-"), str(deger))
        self.end_headers()

    def _json(self, veri, kod=200):
        b = json.dumps(veri, ensure_ascii=False).encode("utf-8")
        self._basliklar(kod, Content_Type="application/json; charset=utf-8", Content_Length=len(b), Cache_Control="no-store")
        if self.command != "HEAD":
            self.wfile.write(b)

    def _izinli(self, yol: str) -> bool:
        """Yalnızca bu bilgisayardaki GözcüAI sayfasından gelen istekler.
        Host denetimi DNS yeniden bağlamayı, Origin ve Sec-Fetch-Site denetimi başka sitelerin arka planda istek
        göndermesini (silme, analiz başlatma, görüntüleri sayfasına gömme) engeller."""
        host = (self.headers.get("Host") or "").lower()
        izinli = getattr(self.server, "izinli_hostlar", None)
        if host not in izinli if izinli else not _ip_ya_da_bu_bilgisayar(host):
            return False
        # Başka sayfadaki bağlantıyla yalnızca ana sayfa açılabilir
        if self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site") and not (
                yol == "/" and self.command == "GET" and self.headers.get("Sec-Fetch-Mode") == "navigate"):
            return False
        koken = self.headers.get("Origin")
        return koken is None or self.command in ("GET", "HEAD") or urllib.parse.urlsplit(koken).netloc.lower() == host

    def _dosya(self, kok: str, goreli: str):
        parcalar = [p for p in goreli.split("/") if p]
        # Ters eğik çizgi ve iki nokta Windows'ta başka sürücüye ya da ağdaki bilgisayara (\\sunucu\...) götürür:
        # bu yollara hiç bakılmaz (bakmak bile oturum bilgisini o bilgisayara gönderirdi)
        if any(p in (".", "..") or re.search(r'[\\:*?"<>|\x00-\x1f]', p) for p in parcalar):
            return self.send_error(HTTPStatus.FORBIDDEN)
        kok = os.path.realpath(kok)
        tam = os.path.realpath(os.path.join(kok, *parcalar))
        if tam != kok and not tam.startswith(kok + os.sep):       # klasör içinden dışarı bağlantı (junction)
            return self.send_error(HTTPStatus.FORBIDDEN)
        if tam == kok:
            tam = os.path.join(kok, "index.html")
        if not os.path.isfile(tam):
            return self.send_error(HTTPStatus.NOT_FOUND)
        tip = mimetypes.guess_type(tam)[0] or "application/octet-stream"
        ek = {}
        if tip == "text/html":
            if kok == os.path.realpath(STATIK):
                with open(tam, encoding="utf-8") as f:       # satır sonları \n: tarayıcı da özeti böyle hesaplar
                    ek["Content_Security_Policy"] = _csp(re.findall(r"<script>(.*?)</script>", f.read(), re.S))
            else:
                ek["Content_Security_Policy"] = _csp([BETIK])
        if tip.startswith("text/") or tip in ("application/json", "application/javascript"):
            tip += "; charset=utf-8"
        with open(tam, "rb") as f:
            boyut = os.fstat(f.fileno()).st_size
            bas, son, kod = 0, boyut - 1, HTTPStatus.OK
            aralik = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", self.headers.get("Range", ""))
            if aralik and boyut and (aralik[1] or aralik[2]):
                if aralik[1]:
                    bas = int(aralik[1])
                    son = min(int(aralik[2]), boyut - 1) if aralik[2] else boyut - 1
                else:
                    bas = max(0, boyut - int(aralik[2]))
                if bas > son:
                    return self._basliklar(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, Content_Range=f"bytes */{boyut}",
                                           Content_Length=0)
                kod = HTTPStatus.PARTIAL_CONTENT
                ek["Content_Range"] = f"bytes {bas}-{son}/{boyut}"
            self._basliklar(kod, Content_Type=tip, Accept_Ranges="bytes", Content_Length=son - bas + 1,
                            Cache_Control="no-cache", **ek)
            if self.command != "HEAD":
                f.seek(bas)
                self._gonder(f, son - bas + 1)

    def _gonder(self, f, kalan: int):
        while kalan > 0:
            parca = f.read(min(1 << 20, kalan))
            if not parca:
                break
            self.wfile.write(parca)
            kalan -= len(parca)

    def _istek(self, islev):
        u = urllib.parse.urlsplit(self.path)
        if not self._izinli(u.path):
            return self.send_error(HTTPStatus.FORBIDDEN)
        return islev(u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()})

    def do_GET(self):
        self._istek(self._get)

    do_HEAD = do_GET

    def do_POST(self):
        self._istek(self._post)

    # --- GET ---
    def _get(self, yol: str, q: dict):
        if yol == "/api/saglik":
            return self._json({"ok": True, "ffmpeg": ffmpeg_yolu() is not None, "surum": SURUM,
                               "turler": {t: {"ad": x.kisa, "renk": x.renk} for t, x in TURLER.items()}})
        if yol == "/api/durum":
            i = ISLER.get(q.get("is", ""))
            return self._json(i.ozet()) if i else self._json({"hata": "iş yok"}, 404)
        if yol == "/api/aktif":       # sayfa yenilenince süren analize yeniden bağlanmak için
            return self._json([i.ozet() for i in sorted(list(ISLER.values()), key=lambda i: i.bas_t) if i.suruyor()])
        if yol == "/api/isler":
            return self._json(biten_isler())
        if yol == "/api/olaylar":
            olaylar, tarihsiz = butun_olaylar(q)
            return self._json({"toplam": len(olaylar), "tarihsiz": tarihsiz, "olaylar": olaylar[:EN_COK_OLAY]})
        if yol == "/api/olaylar.csv":
            f = io.StringIO(newline="")
            csv_yaz(f, butun_olaylar(q)[0], kayitli=True)
            b = f.getvalue().encode("utf-8-sig")
            self._basliklar(200, Content_Type="text/csv; charset=utf-8", Content_Length=len(b), Cache_Control="no-store",
                            Content_Disposition=f'attachment; filename="gozcu_olaylar_{time.strftime("%Y%m%d_%H%M")}.csv"')
            return self.wfile.write(b) if self.command != "HEAD" else None
        if yol in ("/api/zip", "/api/inceleme"):
            klasor = is_klasoru(q.get("is"))
            if not klasor:
                return self._json({"hata": "analiz bulunamadı"}, 404)
            return self._zip(klasor) if yol == "/api/zip" else self._json(inceleme_durumu(klasor))
        if yol.startswith("/is/"):
            return self._dosya(ISLER_KOK, urllib.parse.unquote(yol[4:]))
        return self._dosya(STATIK, urllib.parse.unquote(yol))

    def _zip(self, klasor: str):
        with tempfile.TemporaryFile() as f:        # bellekte değil diskte: klipler yüzlerce MB olabilir
            if self.command != "HEAD":
                zip_olustur(klasor, f)
            boyut = f.tell()
            f.seek(0)
            self._basliklar(200, Content_Type="application/zip", Content_Length=boyut, Cache_Control="no-store",
                            Content_Disposition=f'attachment; filename="gozcu_{os.path.basename(klasor)}.zip"')
            self._gonder(f, boyut)

    # --- POST ---
    def _boyut(self) -> int:
        b = self.headers.get("Content-Length") or ""
        return int(b) if b.isascii() and b.isdigit() and len(b) < 19 else 0

    def _post(self, yol: str, q: dict):
        kimlik = q.get("is", "")
        if yol == "/api/analiz":
            return self._yukle(q)
        if yol == "/api/durdur":
            i = ISLER.get(kimlik)
            if i:
                i.durdur_bas()
            return self._json({"ok": bool(i)})
        if yol == "/api/sil":
            return self._json(*is_sil(kimlik))
        if yol not in ("/api/inceleme", "/api/dogrula"):
            return self.send_error(HTTPStatus.NOT_FOUND)
        klasor = is_klasoru(kimlik)
        if not klasor:
            return self._json({"hata": "analiz bulunamadı"}, 404)
        if yol == "/api/dogrula":
            return self._json(*video_dogrula(klasor))
        if not 0 < self._boyut() <= EN_COK_JSON:
            return self._json({"hata": "geçersiz istek"}, 400)
        try:
            return self._json(inceleme_durumu(klasor, json.loads(self.rfile.read(self._boyut()))))
        except inc.GecersizIslem as e:
            return self._json({"hata": str(e)}, 400)
        except (ValueError, RecursionError):
            return self._json({"hata": "geçersiz istek"}, 400)

    def _yukle(self, q: dict):
        boyut = self._boyut()
        if not boyut:
            return self._json({"hata": "video gelmedi"}, 400)
        os.makedirs(ISLER_KOK, exist_ok=True)
        if boyut > shutil.disk_usage(ISLER_KOK).free - BOS_YER_PAYI:
            return self._json({"hata": "diskte yeterli yer yok"}, 507)
        ad = re.split(r"[\\/]", q.get("ad", "video.mp4"))[-1][:200]
        dosya = guvenli_ad(ad)
        kimlik, klasor = yeni_klasor(ISLER_KOK, os.path.splitext(dosya)[0])
        video = os.path.join(klasor, "girdi", dosya)
        os.mkdir(os.path.dirname(video))
        hata, kod, kalan = "yükleme yarıda kaldı", 400, boyut
        try:
            with open(video, "wb") as f:
                while kalan > 0:
                    parca = self.rfile.read(min(1 << 20, kalan))
                    if not parca:
                        break
                    if kalan == boyut and not video_mu(parca[:1024]):
                        hata, kod = "Bu dosya bir video değil.", 415
                        break
                    f.write(parca)
                    kalan -= len(parca)
        except KOPMA:
            self.close_connection = True
        except OSError as e:
            hata, kod = f"video yazılamadı: {e.strerror}", 507
        if kalan:
            shutil.rmtree(klasor, ignore_errors=True)
            return None if self.close_connection and kod == 400 and hata.startswith("yükleme") else self._json({"hata": hata}, kod)
        evet = lambda k: q.get(k, "1") == "1"   # noqa: E731
        secenek = {"kamera": "drone" if q.get("kamera") == "drone" else "sabit",
                   **{k: evet(k) for k in ("kaza", "kavga", "video", "tr", "dilim")}}
        ISLER[kimlik] = i = Is(kimlik, klasor, video, ad or dosya, secenek)
        SIRA.put(i)
        return self._json({"is": kimlik})


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--adres", default="127.0.0.1", help="Yalnızca bu bilgisayardan erişim için 127.0.0.1")
    p.add_argument("--tarayici-acma", action="store_true")
    a = p.parse_args()
    mimetypes.add_type("video/mp4", ".mp4")
    os.makedirs(ISLER_KOK, exist_ok=True)
    yarim_kalanlari_temizle()
    s = ThreadingHTTPServer((a.adres, a.port), Isleyici)
    s.izinli_hostlar = izinli_hostlar(a.adres, a.port)
    threading.Thread(target=isci, daemon=True).start()
    adres = f"http://{a.adres if s.izinli_hostlar else '127.0.0.1'}:{a.port}/"
    print(f"[*] GözcüAI arayüzü: {adres}  (kapatmak için Ctrl+C)", flush=True)
    if not s.izinli_hostlar:
        print("[UYARI] Ağa açık çalışıyor: parola yok, ağdaki herkes videoları görebilir ve silebilir.", flush=True)
    if not a.tarayici_acma:
        threading.Timer(0.8, lambda: webbrowser.open(adres)).start()
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for i in list(ISLER.values()):
            i.durdur_bas()


if __name__ == "__main__":
    main()
