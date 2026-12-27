"""
Sabit kamerada hiç kıpırdamayan şüpheli 'araç' tespitlerini ayıklar.

Yüksekten bakışta çalı, çöp kutusu, kar yığını gibi koyu ve köşeli nesneler düşük güvenle araç
sanılabiliyor (Kompozitorov 2016: çalı 0,56 güvenle 'araç'). Gerçek park etmiş araçlardan şu üç
koşulun birlikte sağlanmasıyla ayrılır: iz hiç yer değiştirmedi, modelin ortalama güveni düşük
(tek karelik yüksek güven yetmez: çalı 0,47-0,66 arasında oynuyor) ve nesne yolun (araçların geçtiği yerin) üstünde değil.
"""

from __future__ import annotations

from .kurallar import Iz


class DuraganSuzgec:

    def __init__(self, yol, min_guven: float = 0.65, min_hareket_boy: float = 0.5,
                 yol_komsuluk: int = 2):
        self.yol = yol                    # YolHaritasi ya da onu döndüren çağrılabilir
        self.min_guven = min_guven
        self.min_hareket_boy = min_hareket_boy
        self.yol_komsuluk = yol_komsuluk  # hücre; bu kadar yakında yol varsa nesne yoldadır
        self._ilk: dict[int, tuple[float, float]] = {}
        self._guven: dict[int, tuple[float, int]] = {}   # iz_id -> (toplam, adet)
        self._oynadi: set[int] = set()

    def sifirla(self):
        self._ilk.clear()
        self._guven.clear()
        self._oynadi.clear()

    def _yolda(self, iz: Iz) -> bool:
        yol = self.yol() if callable(self.yol) else self.yol
        h = yol.a.hucre_px
        i, j = int((iz.kutu[0] + iz.kutu[2]) / 2 // h), int(iz.kutu[3] // h)
        k = self.yol_komsuluk
        return any(yol.sayim.get((i + di, j + dj), 0) > 0
                   for di in range(-k, k + 1) for dj in range(-k, k + 1))

    def supheli(self, iz: Iz) -> bool:
        i = iz.iz_id
        ilk = self._ilk.setdefault(i, iz.merkez_ref)
        top, n = self._guven.get(i, (0.0, 0))
        top, n = top + iz.guven, n + 1
        self._guven[i] = (top, n)
        if i not in self._oynadi:
            yer = ((iz.merkez_ref[0] - ilk[0]) ** 2 + (iz.merkez_ref[1] - ilk[1]) ** 2) ** 0.5
            if yer >= self.min_hareket_boy * iz.boy_ref:
                self._oynadi.add(i)
        return (i not in self._oynadi and top / n < self.min_guven
                and not self._yolda(iz))

    def suz(self, izler: list[Iz]) -> list[Iz]:
        return [iz for iz in izler if not self.supheli(iz)]
