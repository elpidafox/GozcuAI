"""
Arka plan iş parçacıkları: disk/video okuma ve video yazma ana döngüyü bekletmesin.

OpenCV'nin decode/encode işlemleri Python GIL'ini bırakır; bu yüzden ayrı bir
iş parçacığı, GPU tespiti sürerken bir sonraki kareyi gerçekten paralel hazırlar.
Ölçüm (FullHD JPEG, RTX 4060 Laptop): okuma+decode ~46 ms/kare, mp4 yazma
~36 ms/kare — ikisi de ana döngüden çıkarılır.
"""

from __future__ import annotations

import queue
import threading

_BITTI = object()


def onden_getir(kaynak, tampon: int = 8):
    """Bir üreteci (ör. KareKaynagi) arka planda tüketip öğelerini sırayla verir."""
    q: queue.Queue = queue.Queue(maxsize=tampon)
    dur = threading.Event()
    hata: list[BaseException] = []

    def calis():
        try:
            for oge in kaynak:
                while not dur.is_set():
                    try:
                        q.put(oge, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if dur.is_set():
                    return
        except BaseException as e:   # okuma hatası ana iş parçacığında yeniden fırlatılır
            hata.append(e)
        finally:
            while True:
                try:
                    q.put(_BITTI, timeout=0.1)
                    break
                except queue.Full:
                    if dur.is_set():
                        break

    t = threading.Thread(target=calis, daemon=True)
    t.start()
    try:
        while True:
            oge = q.get()
            if oge is _BITTI:
                break
            yield oge
        if hata:
            raise hata[0]
    finally:
        dur.set()
        t.join(timeout=2)


class ArkaPlanYazici:
    """
    Kareleri arka planda bir cv2.VideoWriter'a yazar. Kuyruk doluysa ana döngü
    bekler (bellek sınırsız büyümesin).
    """

    def __init__(self, yazici_olustur, tampon: int = 16, en_cok_genislik: int = 0):
        """yazici_olustur: (genislik, yukseklik) -> cv2.VideoWriter
        en_cok_genislik: kare bundan genişse yazmadan önce (arka planda) küçültülür; 0: kapalı.
        4K/8K çıktıyı tam boy yazmak ana döngüyü bekletiyordu (4K'da ~60 ms/kare)."""
        self._olustur = yazici_olustur
        self._en_cok = en_cok_genislik
        self._q: queue.Queue = queue.Queue(maxsize=tampon)
        self._t = threading.Thread(target=self._calis, daemon=True)
        self._t.start()

    def yaz(self, kare):
        self._q.put(kare)

    def kapat(self):
        self._q.put(_BITTI)
        self._t.join()

    def _calis(self):
        yazici = None
        while True:
            kare = self._q.get()
            if kare is _BITTI:
                break
            if self._en_cok and kare.shape[1] > self._en_cok:
                import cv2
                oran = self._en_cok / kare.shape[1]
                kare = cv2.resize(kare, (self._en_cok, int(round(kare.shape[0] * oran / 2)) * 2),
                                  interpolation=cv2.INTER_AREA)
            if yazici is None:
                h, w = kare.shape[:2]
                yazici = self._olustur(w, h)
            yazici.write(kare)
        if yazici is not None:
            yazici.release()
