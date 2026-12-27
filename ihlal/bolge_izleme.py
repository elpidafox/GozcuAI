"""Kaza ve kavga sınıflandırıcılarının ortak bölümü: hareket görüntüsü için gri kare arabelleği, kare kare
aynı bölgenin izlenmesi ve aynı yerde kısa sürede ikinci olay yazılmaması."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Bolge:
    merkez: np.ndarray
    boy: float
    olasiliklar: deque = field(default_factory=lambda: deque(maxlen=32))
    son_t: float = 0.0
    kisi_merkezleri: deque = field(default_factory=lambda: deque(maxlen=32))   # kavga: (t, kişilerin merkezi, boyu)


class BolgeIzleyici:
    def _izlemeyi_kur(self):
        self._kareler: deque = deque(maxlen=16)     # (t, gri kare)
        self._bolgeler: list[Bolge] = []
        self._olaylar: list[tuple[float, np.ndarray]] = []
        self.son_bolgeler: list[tuple[tuple, float]] = []   # çizim için: (kutu, ortalama olasılık)

    def sahne_degisti(self):
        self._kareler.clear()
        self._bolgeler.clear()
        self._olaylar.clear()       # yeni görüntüde aynı yerdeki olay başka olaydır

    def _gri_ekle(self, t: float, kare: np.ndarray) -> np.ndarray | None:
        """Kareyi arabelleğe koyar; hareket görüntüsüne yetecek geçmiş yoksa None döner."""
        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        self._kareler.append((t, gri))
        self.son_bolgeler = []
        yeter = len(self._kareler) >= 3 and t - self._kareler[0][0] >= 2 * self.ayarlar.aralik_s * 0.75
        return gri if yeter else None

    def _onceki_kareler(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """t - 2d ve t - d anlarına en yakın gri kareler."""
        en_yakin = lambda h: min(self._kareler, key=lambda k: abs(k[0] - h))[1]   # noqa: E731
        d = self.ayarlar.aralik_s
        return en_yakin(t - 2 * d), en_yakin(t - d)

    def _bolge_bul(self, t: float, kutu, tek_kume: bool) -> Bolge:
        """Kutuya önceki karelerden uyan bölge, yoksa yenisi. tek_kume: bir karede bölgeye bir küme eşlenir."""
        merkez = np.array([(kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2])
        boy = float(kutu[3] - kutu[1])
        b = min(self._bolgeler, key=lambda x: np.linalg.norm(x.merkez - merkez), default=None)
        if (b is None or np.linalg.norm(b.merkez - merkez) > self.ayarlar.eslesme_boy * max(b.boy, boy)
                or (tek_kume and b.son_t == t)):
            b = Bolge(merkez, boy)
            self._bolgeler.append(b)
        b.merkez, b.boy, b.son_t = merkez, boy, t
        return b

    def _ortalama(self, b: Bolge, kutu) -> tuple[int, float]:
        """Son `pencere` olasılığın (sayısı, ortalaması)."""
        son = list(b.olasiliklar)[-self.ayarlar.pencere:]
        ort = sum(son) / len(son)
        self.son_bolgeler.append((kutu, ort))
        return len(son), ort

    def _yakinda_yazildi(self, t: float, b: Bolge) -> bool:
        return any(t - t0 < self.ayarlar.tekrar_s and np.linalg.norm(m0 - b.merkez) < 2 * b.boy
                   for t0, m0 in self._olaylar)

    def _eskileri_at(self, t: float):
        self._bolgeler = [b for b in self._bolgeler if t - b.son_t <= 1.0]
