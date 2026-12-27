"""
Trafik akışı haritası: ters yönü elle bölge çizmeden, videonun kendisinden öğrenir.

Fikir: Yol, kabaca şerit genişliğinde hücrelere bölünür (referans
koordinatlarında). Bir hücreden geçen her araç o hücreye kendi hareket
yönünü "oy" olarak bırakır. Yeterince araç aynı yönde geçtiğinde hücrenin
"beklenen yönü" belirlenir. Sonradan o hücrede bu yöne ters giden araç ters
yöndedir.

Önemli ayrıntılar:
  - Her araç bir hücrede tek oy sayılır (yavaş araç fazla oy biriktiremez).
  - Araç sorgulanırken KENDİ oyu hesaba katılmaz; aksi halde ters giden
    tek araç kendi hücresini "doğru" ilan ederdi.
  - Oyların tutarlılığı (birim vektörlerin bileşke uzunluğu / oy sayısı)
    düşükse — ör. iki yönlü yolun ortasında iki yönün karıştığı hücreler —
    karar verilmez. Yanlış alarm yerine sessizlik tercih edilir.
  - Oylar 'unutma_s' sonra silinir; drone uzun süre yer değiştirdiğinde
    veya trafik düzeni değiştiğinde harita kendini yeniler.
  - Hücre boyu ilk araçların medyan boyundan belirlenir: yükseklikten
    bağımsız olarak hücre ≈ 0,6 araç boyu ≈ bir şerit genişliği.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AkisAyarlari:
    hucre_boy_orani: float = 0.6   # hücre kenarı = medyan araç boyu x oran
    min_oy: int = 3                # karar için hücrede en az bu kadar FARKLI araç
    min_tutarlilik: float = 0.75   # bileşke uzunluğu / oy sayısı
    unutma_s: float = 120.0
    boy_ornek: int = 10            # hücre boyu bu kadar araç örneğinden belirlenir
    olgun_s: float = 20.0          # trafik sayımına (refüj sınaması) güvenmek için öğrenme süresi
    olgun_arac: int = 20           # ve en az bu kadar farklı araç


class AkisHaritasi:

    def __init__(self, ayarlar: AkisAyarlari | None = None):
        self.ayarlar = ayarlar or AkisAyarlari()
        self.sifirla()

    def sifirla(self):
        """Sahne değişince (kamera hareketi kestirilemedi vb.) tüm bilgi silinir."""
        self.hucre: float | None = None
        self._boylar: list[float] = []
        self._bekleyen: list[tuple] = []
        # hücre -> {iz_id: [vx_toplam, vy_toplam, son_t]}
        self._oylar: dict[tuple[int, int], dict[int, list]] = {}
        self._ilk_t: float | None = None   # hücre boyunun belirlendiği an
        self._oy_verenler: set[int] = set()

    # ------------------------------------------------------------------

    def ogren(self, iz_id: int, merkez, yon, boy: float, t: float):
        """Hareketli bir aracın bu andaki konumunu ve birim hareket yönünü ekler."""
        if self.hucre is None:
            self._boylar.append(boy)
            self._bekleyen.append((iz_id, tuple(merkez), tuple(yon), t))
            if len(set(i for i, *_ in self._bekleyen)) >= self.ayarlar.boy_ornek:
                self.hucre = float(np.median(self._boylar)) * self.ayarlar.hucre_boy_orani
                self._ilk_t = t
                for b in self._bekleyen:
                    self._ekle(*b)
                self._bekleyen.clear()
            return
        self._ekle(iz_id, merkez, yon, t)

    def beklenen_yon(self, merkez, iz_id: int, t: float) -> np.ndarray | None:
        """Bu konumda diğer araçların çoğunluğunun gittiği birim yön; belirsizse None."""
        if self.hucre is None:
            return None
        oylar = self._oylar.get(self._anahtar(merkez))
        if not oylar:
            return None
        a = self.ayarlar
        vektorler = []
        for i, (vx, vy, son_t) in oylar.items():
            if i == iz_id or t - son_t > a.unutma_s:
                continue
            n = np.hypot(vx, vy)
            if n > 1e-9:
                vektorler.append((vx / n, vy / n))
        if len(vektorler) < a.min_oy:
            return None
        bilesik = np.sum(vektorler, axis=0)
        uzunluk = float(np.linalg.norm(bilesik))
        if uzunluk / len(vektorler) < a.min_tutarlilik:
            return None
        return bilesik / uzunluk

    def trafik(self, merkez, iz_id: int, t: float, komsu: int = 0) -> int | None:
        """
        Bu konumdan (komsu > 0 ise çevresindeki hücrelerden de) son 'unutma_s' içinde
        geçmiş DİĞER araçların sayısı. Akış yeterince uzun öğrenilmediyse None: videonun
        başında bir şeridin ilk aracı önünde henüz kimse geçmemiş hücrelerde ilerler.
        Sahne modelinin yanlış bulduğu alanları elemek için: araçların olağan
        biçimde geçtiği yer refüj değildir; hiç araç geçmeyen yer (çatı) yol değildir.
        """
        a = self.ayarlar
        if (self.hucre is None or t - self._ilk_t < a.olgun_s
                or len(self._oy_verenler) < a.olgun_arac):
            return None
        i0, j0 = self._anahtar(merkez)
        araclar = set()
        for i in range(i0 - komsu, i0 + komsu + 1):
            for j in range(j0 - komsu, j0 + komsu + 1):
                for k, o in self._oylar.get((i, j), {}).items():
                    if k != iz_id and t - o[2] <= self.ayarlar.unutma_s:
                        araclar.add(k)
        return len(araclar)

    def guvenli_hucreler(self, t: float):
        """Çizim için: (hücre merkezi, beklenen yön) — kararı kesin olan hücreler."""
        if self.hucre is None:
            return
        for (i, j) in list(self._oylar):
            m = ((i + 0.5) * self.hucre, (j + 0.5) * self.hucre)
            y = self.beklenen_yon(m, -1, t)
            if y is not None:
                yield np.array(m), y

    # ------------------------------------------------------------------

    def _anahtar(self, merkez) -> tuple[int, int]:
        return int(np.floor(merkez[0] / self.hucre)), int(np.floor(merkez[1] / self.hucre))

    def _ekle(self, iz_id, merkez, yon, t):
        self._oy_verenler.add(iz_id)
        hucre = self._oylar.setdefault(self._anahtar(merkez), {})
        oy = hucre.setdefault(iz_id, [0.0, 0.0, t])
        oy[0] += yon[0]
        oy[1] += yon[1]
        oy[2] = t
        # Seyrek temizlik: eski oyları at
        if len(hucre) > 64:
            for i in [i for i, o in hucre.items() if t - o[2] > self.ayarlar.unutma_s]:
                del hucre[i]
