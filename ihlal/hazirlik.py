"""Analizi başlatma: kamera türüne göre modeller, calistir.py komutu, çıktı klasörü ve sürecin izlenmesi.
Pencereli program (gozcu.py) ve web arayüzü (arayuz/sunucu.py) ortak kullanır; ikisi de aynı ayarlarla çalışır."""

from __future__ import annotations

import datetime as dt
import os
import re
import subprocess
import sys
import threading

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PENCERESIZ = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
_ILERLEME = re.compile(r"\[ILERLEME\] (\d+)/(\d+|\?)")
_KLASOR_KILIDI = threading.Lock()


def model_yolu(ad: str) -> str | None:
    """modeller/ klasöründeki (yolo26s.pt için proje klasöründeki) model; yoksa None."""
    yol = os.path.join(KOK, ad) if ad == "yolo26s.pt" else os.path.join(KOK, "modeller", ad)
    return yol if os.path.exists(yol) else None


def sahne_modelleri(sabit: bool = False) -> list[str]:
    """Kamera türüne göre kullanılacak sahne modelleri (yaya geçidi; drone'da ayrıca refüj ve yol)."""
    if sabit:
        # MOBESE yerden/direkten eğik bakar: yerden çekilmiş verilerle eğitilen geçit modeli.
        # yol/refüj modelleri yukarıdan bakışla eğitildi, eğik bakışta kullanılmaz.
        adlar = ("yaya_gecidi.pt",)
    else:
        # Özel sınıflar genelden önce (CokluSahne ilk bulan modeli kullanır): geçit, refüj, yol
        gecit = "yaya_gecidi_drone.pt" if model_yolu("yaya_gecidi_drone.pt") else "yaya_gecidi.pt"
        adlar = (gecit, "refuj.pt", "sahne.pt", "yol.pt")
    return [y for y in map(model_yolu, adlar) if y]


def yeni_klasor(kok: str, ad: str) -> tuple[str, str]:
    """kok altında <tarih>_<ad> klasörü açar; (klasör adı, yolu). Aynı saniyede aynı adla gelen iki video aynı
    klasöre yazılmasın diye klasör varsa sonuna _2, _3 ... eklenir."""
    taban = f"{dt.datetime.now():%Y%m%d_%H%M%S}_{ad}"
    os.makedirs(kok, exist_ok=True)
    with _KLASOR_KILIDI:
        kimlik, n = taban, 1
        while os.path.exists(os.path.join(kok, kimlik)):
            n += 1
            kimlik = f"{taban}_{n}"
        klasor = os.path.join(kok, kimlik)
        os.mkdir(klasor)
    return kimlik, klasor


def analiz_komutu(video: str, cikti: str, secenek: dict, video_adi: str | None = None) -> list[str]:
    """secenek: kamera ("sabit" | "drone"), kaza, kavga, video, tr, dilim, arayuz (verilmeyen: açık)."""
    acik = lambda ad: secenek.get(ad, True)   # noqa: E731
    sabit = secenek["kamera"] == "sabit"
    # pythonw.exe (.bat ile açılış) yerine python.exe: çıktı akışı güvenilir okunur
    komut = [sys.executable.replace("pythonw.exe", "python.exe"), "-u", os.path.join(KOK, "calistir.py"),
             "--kaynak", video, "--cikti", cikti]
    if video_adi:
        komut.append("--video-adi=" + video_adi)      # "=" ile: ad "-" ile başlasa da seçenek sanılmaz
    if acik("arayuz"):
        komut.append("--arayuz")
    if acik("video"):
        komut.append("--video")
    if sabit:
        komut.append("--sabit")
        if acik("tr"):
            komut += ["--plaka-bicimi", "TR"]
        if not acik("kaza"):
            komut += ["--kaza-sinif-kapali", "--duran-arac-kapali"]
        if not acik("kavga"):
            komut.append("--kavga-kapali")
        if not acik("arayuz"):
            komut.append("--arac-kaydi-kapali")
    elif not acik("dilim"):   # sahne modelleri ve drone'da dilimli tespit calistir.py'de varsayılan
        komut += ["--dilim", "0"]
    return komut


class AnalizSureci:
    """calistir.py sürecini çalıştırır ve çıktısını satır satır bildirir."""

    def __init__(self):
        self.durdur = threading.Event()
        self._surec: subprocess.Popen | None = None

    def calistir(self, komut: list[str], satir_geldi, ilerledi) -> int:
        """satir_geldi(satır); ilerledi(kare, toplam | None). Döner: çıkış kodu."""
        self._surec = subprocess.Popen(komut, cwd=KOK, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                       creationflags=PENCERESIZ, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if self.durdur.is_set():          # süreç açılırken durdurulduysa
            self._surec.terminate()
        gorulen = set()                   # kütüphane uyarıları her karede tekrarlanabiliyor
        for satir in self._surec.stdout:
            satir = satir.rstrip()
            m = _ILERLEME.match(satir)
            if m:
                ilerledi(int(m[1]), int(m[2]) if m[2] != "?" else None)
            elif satir and satir not in gorulen:
                if satir.startswith("WARNING"):
                    gorulen.add(satir)
                satir_geldi(satir)
        return self._surec.wait()

    def dur(self) -> None:
        self.durdur.set()
        s = self._surec
        if s and s.poll() is None:
            s.terminate()
