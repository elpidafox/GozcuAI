"""
Kaza sonrası belirti: akan trafikte aniden duran araç. Sabit kamera.

Kaza sınıflandırıcısı (kaza_siniflandirici.py) çarpışma anının hareket görüntüsüne bakar; uzaktaki
otoyol kameralarında ve tek araçlı kazalarda (bariyere çarpma, yoldan çıkma) temas anı küçük ve
kısa olduğundan çoğunu kaçırır (doğrulamada otoyol %8, tek araç %10). Kazadan sonra ise iz açıktır:
hareket eden araç durur ve kıpırdamaz, çevresindeki trafik akmaya devam eder.

Kural (her araç izi için, t0 = şimdi - durma_s):
  1. t0'dan 1 sn önce araç en az `hareket` x yükseklik yol almıştı (hareketliydi; park eden araç değil)
  2. t0'dan şimdiye kadar konumu `kipirti` x yükseklikten fazla değişmedi (durdu)
  3. bu sırada sahnede en az `akis` başka araç hareket ediyor (kuyrukta ya da kırmızıda hep birlikte
     duran araçlar değil)
Olay t0 anına yazılır (kaza anına en yakın, durma başlangıcı).

Ölçüm (egitim/kaza_duran_olc.py, ACCIDENT doğrulama 150 video + 19 MOBESE trafik videosu, 28.11):
  sınıflandırıcıyla birlikte doğrulama 45 -> 54/150, TEST (bir kez) 60 -> 68/201; trafikte +5 yanlış alarm
  (kırmızıda kuyruğun başı, kazadan sonra bozulan akış).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kutu import iou


@dataclass
class DuranAracAyarlari:
    durma_s: float = 6.0
    hareket: float = 0.3      # yükseklik / sn: durmadan önceki en az hız
    kipirti: float = 0.15     # yükseklik oranı: durma süresince en fazla kayma
    akis: int = 3             # aynı anda hareket eden en az başka araç
    min_boy: float = 0.02     # kutu yüksekliği / kare kısa kenarı
    eslesme_iou: float = 0.3
    kayip_s: float = 0.6      # bu kadar görülmeyen iz kapanır
    tekrar_s: float = 10.0


@dataclass
class DuranAracOlayi:
    t: float
    kutu: tuple


def _m(k):
    return np.array([(k[0] + k[2]) / 2, (k[1] + k[3]) / 2])


class DuranArac:
    def __init__(self, ayarlar: DuranAracAyarlari | None = None):
        self.ayarlar = ayarlar or DuranAracAyarlari()
        self.sahne_degisti()

    def sahne_degisti(self):
        self._izler: list[dict] = []        # {"g": [(t, kutu)], "bitti": bool}
        self._olaylar: list[tuple[float, np.ndarray, float]] = []

    @staticmethod
    def _konum(g, t):
        c = min(g, key=lambda x: abs(x[0] - t))
        return c[1] if abs(c[0] - t) < 0.4 else None

    def _hareketli(self, g, t) -> bool:
        a = self._konum(g, t)
        b = self._konum(g, t + 1.0)
        return a is not None and b is not None and \
            np.linalg.norm(_m(a) - _m(b)) >= self.ayarlar.hareket * (a[3] - a[1])

    def guncelle(self, t: float, kutular, kisa_kenar: int) -> list[DuranAracOlayi]:
        a = self.ayarlar
        kutular = [tuple(map(float, k)) for k in np.asarray(kutular, float).reshape(-1, 4) if k[2] > k[0] and k[3] > k[1]]
        # takip: açgözlü IoU eşleştirme
        acik = [iz for iz in self._izler if t - iz["g"][-1][0] <= a.kayip_s]
        kul = set()
        for iz in acik:
            son = iz["g"][-1][1]
            j = max((j for j in range(len(kutular)) if j not in kul), key=lambda j: iou(son, kutular[j]), default=None)
            if j is not None and iou(son, kutular[j]) > a.eslesme_iou:
                iz["g"].append((t, kutular[j]))
                kul.add(j)
        for j, k in enumerate(kutular):
            if j not in kul:
                acik.append({"g": [(t, k)], "bitti": False})
        # en eski kaydın durma_s + 2 sn ötesi gerekmez
        for iz in acik:
            while len(iz["g"]) > 1 and t - iz["g"][0][0] > a.durma_s + 2.5:
                iz["g"].pop(0)
        self._izler = acik
        self._olaylar = [o for o in self._olaylar if t - o[0] < a.tekrar_s + a.durma_s]
        yeni = []
        t0 = t - a.durma_s
        for iz in self._izler:
            g = iz["g"]
            if iz["bitti"] or g[0][0] > t0 - 1.0:
                continue
            k0 = self._konum(g, t0)
            if k0 is None:
                continue
            h = k0[3] - k0[1]
            if h < a.min_boy * kisa_kenar:
                continue
            once = self._konum(g, t0 - 1.0)
            if once is None or np.linalg.norm(_m(once) - _m(k0)) < a.hareket * h:
                continue
            sonra = [x for x in g if t0 <= x[0] <= t]
            if not sonra or sonra[-1][0] - t0 < a.durma_s - 0.3 or \
                    max(np.linalg.norm(_m(x[1]) - _m(k0)) for x in sonra) > a.kipirti * h:
                continue
            akan = sum(1 for j in self._izler if j is not iz and self._hareketli(j["g"], t0 + a.durma_s / 2))
            if akan < a.akis:
                continue
            iz["bitti"] = True
            m0 = _m(k0)
            if any(t0 - o[0] < a.tekrar_s and np.linalg.norm(o[1] - m0) < 2 * o[2] for o in self._olaylar):
                continue
            self._olaylar.append((t0, m0, h))
            yeni.append(DuranAracOlayi(t0, tuple(int(v) for v in k0)))
        return yeni
