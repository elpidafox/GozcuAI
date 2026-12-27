"""
Kare kaynağı: görüntü klasörü veya video dosyası.

Her ikisi de (kare_adi, kare, zaman_s) üçlüsü üretir. Videoda kare_adi kare numarasıdır,
zaman videonun kendi FPS'inden hesaplanır; 'atla' ile yalnızca her N. kare
işlenir (ör. 30 FPS videoda atla=4 -> 7,5 FPS işleme).
"""

from __future__ import annotations

import os
import sys

import cv2

from .goruntu import kareleri_listele, oku

VIDEO_UZANTILARI = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".ts", ".webm", ".ogv")


def _kisa_yol(yol: str) -> str:
    """
    Windows'ta cv2.VideoCapture Türkçe karakterli yolu açamaz; 8.3 kısa yolu
    (ör. TASAR~1) yalnızca ASCII içerir. Diğer sistemlerde yolu aynen döndürür.
    """
    if sys.platform != "win32" or yol.isascii():
        return yol
    import ctypes
    tampon = ctypes.create_unicode_buffer(32768)
    n = ctypes.windll.kernel32.GetShortPathNameW(os.path.abspath(yol), tampon, len(tampon))
    return tampon.value if 0 < n < len(tampon) else yol


def _olculen_fps(cap, n: int = 30) -> float | None:
    """
    Bazı webm dosyalarında FPS üst verisi zaman tabanı olur (ör. 30000). İlk n karenin
    zaman damgalarından gerçek FPS ölçülür; video başa sarılır.
    """
    zamanlar = []
    for _ in range(n):
        if not cap.read()[0]:
            break
        zamanlar.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if len(zamanlar) < 2 or zamanlar[-1] <= zamanlar[0]:
        return None
    return 1000.0 * (len(zamanlar) - 1) / (zamanlar[-1] - zamanlar[0])


DONANIM_EN_AZ_PIKSEL = 1920 * 1200      # bundan küçük videoyu işlemci daha hızlı çözüyor


def _ilk_zamanlar(cap, n: int = 10) -> list[float]:
    """İlk n karenin zaman damgaları (kareler belleğe alınmaz)."""
    zamanlar = []
    while len(zamanlar) < n and cap.grab():
        zamanlar.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    return zamanlar


def video_ac(yol: str, donanim: bool = True):
    """
    Videoyu açar; 1080p'den büyükse mümkünse ekran kartıyla çözer (cv2 FFmpeg, D3D11/DXVA vb.).
    Ölçüm (27.12, RTX 4060 Laptop, kare başına): 4K 44 ms / yazılım 92 ms; 1080p ve altı 7 ms / yazılım 4 ms.
    Kesilmiş (-c copy) kayıtlarda ekran kartı baştaki birkaç kareyi atlayabiliyor, bütün olay saatleri kayıyordu:
    ilk karelerin zamanları yazılımla çözülenle aynı değilse yazılımla çözülür.
    """
    yol = _kisa_yol(yol)
    cap = cv2.VideoCapture(yol)
    if (not donanim or os.environ.get("GOZCU_YAZILIM_COZME") == "1"
            or cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) <= DONANIM_EN_AZ_PIKSEL):
        return cap
    try:
        hizli = cv2.VideoCapture(yol, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
        if (hizli.isOpened() and hizli.read()[0] and hizli.set(cv2.CAP_PROP_POS_FRAMES, 0)
                and _ilk_zamanlar(hizli) == _ilk_zamanlar(cap) and hizli.set(cv2.CAP_PROP_POS_FRAMES, 0)):
            cap.release()
            return hizli
        hizli.release()
    except (cv2.error, AttributeError):
        pass
    cap.release()
    return cv2.VideoCapture(yol)


def video_mu(yol: str) -> bool:
    return os.path.isfile(yol) and yol.lower().endswith(VIDEO_UZANTILARI)


class KareKaynagi:

    def __init__(self, yol: str, fps: float | None = None, baslangic: str | None = None,
                 bitis: str | None = None, atla: int = 1):
        """
        yol       : görüntü klasörü veya video dosyası
        fps       : klasör için zorunlu kabul edilir (varsayılan 7,5); videoda
                    verilmezse videonun kendi FPS'i kullanılır
        baslangic : klasörde kare adı, videoda saniye
        bitis     : klasörde kare adı, videoda saniye
        atla      : her N. kare işlenir
        """
        if not os.path.exists(yol):
            raise FileNotFoundError(f"Kaynak bulunamadı: {yol}")
        self.yol = yol
        self.atla = max(1, int(atla))
        self.video = video_mu(yol)

        if self.video:
            self._cap = video_ac(yol)
            if not self._cap.isOpened():
                raise IOError(f"Video açılamadı: {yol}")
            ust_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
            toplam = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
            if not fps and not 1 <= ust_fps <= 240:
                gercek = _olculen_fps(self._cap) or 30.0
                toplam = int(toplam / ust_fps * gercek) if toplam else None
                ust_fps = gercek
            self.fps = fps or ust_fps
            self.toplam = toplam
            self._i0 = int(float(baslangic) * self.fps) if baslangic else 0
            self._i1 = int(float(bitis) * self.fps) if bitis else None
        else:
            self.fps = fps or 7.5
            kareler = kareleri_listele(yol)
            i0 = kareler.index(baslangic) if baslangic else 0
            i1 = kareler.index(bitis) if bitis else len(kareler) - 1
            self._kareler = kareler[i0:i1 + 1]
            self.toplam = len(self._kareler)

    @property
    def islenecek(self) -> int | None:
        """Yaklaşık işlenecek kare sayısı (bilinmiyorsa None)."""
        if self.video:
            if self.toplam is None:
                return None
            son = self._i1 if self._i1 is not None else self.toplam
            return max(0, (son - self._i0) // self.atla)
        return (self.toplam + self.atla - 1) // self.atla

    def __iter__(self):
        if self.video:
            yield from self._video()
        else:
            for i in range(0, len(self._kareler), self.atla):
                ad = self._kareler[i]
                yield ad, oku(os.path.join(self.yol, ad)), i / self.fps

    def _video(self):
        cap = self._cap
        if self._i0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, self._i0)
        i = self._i0
        try:
            while self._i1 is None or i <= self._i1:
                if (i - self._i0) % self.atla:
                    if not cap.grab():
                        break
                else:
                    ok, kare = cap.read()
                    if not ok:
                        break
                    yield f"{i:06d}", kare, (i - self._i0) / self.fps
                i += 1
        finally:
            cap.release()


def kucuk_gri(kare, boyut=(64, 36)):
    """Sahne kesmesi karşılaştırması için küçük gri görüntü (float32)."""
    import numpy as np
    return cv2.cvtColor(cv2.resize(kare, boyut, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY).astype(np.float32)


def sahne_kesildi(onceki, simdiki, esik: float = 0.5) -> bool:
    """
    Ardışık iki küçük gri görüntü arasında sahne kesmesi var mı (sabit kamera).
    Normalleştirilmiş çapraz ilinti kullanılır: trafik akarken zemin aynı kalır (ilinti ~0,9+),
    yakınlaştırma ya da başka görüntüye geçişte düşer. Parlaklık değişimi ilintiyi etkilemez.
    """
    a, b = onceki - onceki.mean(), simdiki - simdiki.mean()
    payda = float((a * a).sum() * (b * b).sum()) ** 0.5
    if payda < 1e-6:      # düz renkli kare (başlık ekranı): karşılaştırılamaz
        return False
    return float((a * b).sum()) / payda < esik
