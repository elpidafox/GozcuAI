"""
Kanıt klibi: kaza ve kavga olaylarında olaydan `once_s` önce ile `sonra_s` sonrası arası kısa video.

İşlenen kareler küçültülerek halka arabellekte tutulur (olaylar gecikmeli yazılabildiği için,
ör. duruş doğrulaması ve duran araç kuralı, arabellek `arabellek_s` kadar geriye gider). Olay
gelince klip açılır, arabellekteki uygun kareler yazılır, sonraki kareler `sonra_s` dolana kadar
eklenir. Olay kutusu kırmızı çerçeveyle işaretlenir.
"""

from __future__ import annotations

import os
from collections import deque

import cv2
import numpy as np


class KanitKlibi:
    def __init__(self, klasor: str, once_s: float = 3.0, sonra_s: float = 3.0, arabellek_s: float = 12.0,
                 en_genislik: int = 960):
        self.klasor = klasor
        self.once_s, self.sonra_s, self.arabellek_s = once_s, sonra_s, arabellek_s
        self.en_genislik = en_genislik
        self._ara: deque = deque()             # (t, küçük kare)
        self._acik: list[dict] = []            # {"yazici", "bitis", "kutu", "olcek", "t_olay"}
        self.yazilan: list[str] = []

    def _fps(self) -> float:
        if len(self._ara) < 2:
            return 10.0
        return max(1.0, (len(self._ara) - 1) / max(self._ara[-1][0] - self._ara[0][0], 1e-3))

    def kare(self, t: float, kare: np.ndarray) -> None:
        """Her işlenen karede, çizimden ÖNCE çağrılır."""
        o = min(1.0, self.en_genislik / kare.shape[1])
        k = cv2.resize(kare, None, fx=o, fy=o, interpolation=cv2.INTER_AREA) if o < 1 else kare.copy()
        self._ara.append((t, k, o))
        while self._ara and t - self._ara[0][0] > self.arabellek_s:
            self._ara.popleft()
        for kl in list(self._acik):
            self._yaz(kl, t, k)
            if t >= kl["bitis"]:
                kl["yazici"].release()
                self._acik.remove(kl)

    def _yaz(self, kl, t, k):
        k = k.copy()
        x1, y1, x2, y2 = (int(v * kl["olcek"]) for v in kl["kutu"])
        if abs(t - kl["t_olay"]) <= 2.0:
            cv2.rectangle(k, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(k, f"{kl['etiket']}  t={t:.1f}s", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        kl["yazici"].write(k)

    def olay(self, ad: str, t_olay: float, kutu, etiket: str) -> str | None:
        """t_olay: olayın zamanı (geçmişte olabilir). Döner: klip dosya yolu."""
        if not self._ara:
            return None
        os.makedirs(self.klasor, exist_ok=True)
        yol = os.path.join(self.klasor, ad + ".mp4")
        h, w = self._ara[-1][1].shape[:2]
        yazici = cv2.VideoWriter(yol, cv2.VideoWriter_fourcc(*"mp4v"), self._fps(), (w, h))
        if not yazici.isOpened():
            return None
        kl = {"yazici": yazici, "bitis": t_olay + self.sonra_s, "kutu": kutu, "olcek": self._ara[-1][2],
              "t_olay": t_olay, "etiket": etiket}
        for t, k, _ in self._ara:
            if t >= t_olay - self.once_s and k.shape[:2] == (h, w):
                self._yaz(kl, t, k)
        if self._ara[-1][0] >= kl["bitis"]:
            yazici.release()
        else:
            self._acik.append(kl)
        self.yazilan.append(yol)
        return yol

    def kapat(self) -> None:
        for kl in self._acik:
            kl["yazici"].release()
        self._acik.clear()
