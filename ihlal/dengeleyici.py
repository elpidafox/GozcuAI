"""
Kamera hareketi dengeleyici.

Drone hareket ettiği için yerdeki bir nokta (ör. şerit) her karede başka
bir piksele düşer. Dengeleyici, her kareyi REFERANS karenin (ilk kare)
koordinat sistemine eşleyen dönüşümü hesaplar. Böylece:
  - ihlal bölgeleri bir kez referans karede çizilir, drone hareket etse de
    yerde sabit kalır;
  - araç konumları referans koordinatlarında takip edilir, yani ölçülen hız
    ve yön drone'un değil aracın hareketidir.

Yöntem: ardışık iki kare arasında köşe noktaları seçilir, Lucas-Kanade optik
akışıyla izlenir, RANSAC ile benzerlik dönüşümü (öteleme + dönme + ölçek)
kestirilir. RANSAC hareketli araçlar üzerindeki noktaları aykırı değer
olarak eler. Ardışık dönüşümler zincirlenerek "mevcut kare -> referans"
dönüşümü elde edilir.
"""

from __future__ import annotations

import cv2
import numpy as np


def donustur(M: np.ndarray, noktalar) -> np.ndarray:
    """3x3 dönüşümü (N, 2) noktalara uygular."""
    p = np.asarray(noktalar, dtype=np.float64).reshape(-1, 2)
    ph = np.hstack([p, np.ones((len(p), 1))])
    q = ph @ M.T
    return q[:, :2] / q[:, 2:3]


def olcek(M: np.ndarray) -> float:
    """Dönüşümün ölçek katsayısı (drone yükseklik değişimini yansıtır)."""
    return float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))


class Dengeleyici:

    def __init__(self, hedef_yukseklik: int = 540, min_nokta: int = 30,
                 maks_kose: int = 500):
        # Optik akış küçültülmüş görüntüde hesaplanır (hız için);
        # FullHD'de 2 kat, 4K'da 4 kat küçültme.
        self.hedef_yukseklik = hedef_yukseklik
        self.min_nokta = min_nokta
        self.maks_kose = maks_kose

        self.M = np.eye(3)            # mevcut kare -> referans kare
        self.kopma_sayisi = 0         # dönüşümün kestirilemediği kare sayısı
        self._onceki_gri = None
        self._onceki_kose = None
        self._kucultme = 1
        self._kose_yasi = 0           # köşeler kaç karedir yeniden seçilmedi

    # Köşe seçimi (goodFeaturesToTrack) her karede ~20 ms sürer. Bunun yerine bir
    # önceki adımda yer zeminine ait olduğu doğrulanan (RANSAC iç) noktalar bir
    # sonraki karede yeniden kullanılır; sayıları azalınca veya belirli aralıkla
    # (yeni giren bölgeleri kapsamak için) yeniden seçilir.
    YENILEME_ARALIGI = 10

    def guncelle(self, kare: np.ndarray) -> np.ndarray:
        """Yeni kareyi işler, 'bu kare -> referans' dönüşümünü döndürür."""
        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY) if kare.ndim == 3 else kare
        s = max(1, round(gri.shape[0] / self.hedef_yukseklik))
        if s > 1:
            gri = cv2.resize(gri, None, fx=1.0 / s, fy=1.0 / s, interpolation=cv2.INTER_AREA)

        izlenen = None
        if self._onceki_gri is not None:
            sonuc = self._ardisik_donusum(gri, s)   # önceki kare -> bu kare
            if sonuc is None:
                # Kestirilemezse kamera bu karede hareket etmemiş varsayılır.
                self.kopma_sayisi += 1
            else:
                A, izlenen = sonuc
                self.M = self.M @ np.linalg.inv(A)

        self._onceki_gri = gri
        self._kucultme = s
        self._kose_yasi += 1
        if (izlenen is not None and len(izlenen) >= self.maks_kose // 3
                and self._kose_yasi < self.YENILEME_ARALIGI):
            self._onceki_kose = izlenen.reshape(-1, 1, 2).astype(np.float32)
        else:
            self._onceki_kose = cv2.goodFeaturesToTrack(
                gri, maxCorners=self.maks_kose, qualityLevel=0.01, minDistance=8
            )
            self._kose_yasi = 0
        return self.M.copy()

    def _ardisik_donusum(self, gri: np.ndarray, s: int):
        """(önceki -> bu kare dönüşümü, bu karedeki iç noktalar) ya da None."""
        if self._onceki_kose is None or len(self._onceki_kose) < self.min_nokta:
            return None
        if s != self._kucultme or gri.shape != self._onceki_gri.shape:
            return None

        yeni, durum, _ = cv2.calcOpticalFlowPyrLK(self._onceki_gri, gri, self._onceki_kose, None)
        if yeni is None:
            return None
        iyi = durum.reshape(-1).astype(bool)
        eski_p = self._onceki_kose.reshape(-1, 2)[iyi]
        yeni_p = yeni.reshape(-1, 2)[iyi]
        if len(eski_p) < self.min_nokta:
            return None

        A2, ic = cv2.estimateAffinePartial2D(
            eski_p, yeni_p, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if A2 is None or ic is None or int(ic.sum()) < self.min_nokta:
            return None

        # Küçültülmüş koordinatlardan tam çözünürlüğe: öteleme s ile ölçeklenir.
        A = np.eye(3)
        A[:2, :2] = A2[:, :2]
        A[:2, 2] = A2[:, 2] * s

        # Görüntü dışına çıkan noktalar bir sonraki karede izlenemez
        h, w = gri.shape
        ic_noktalar = yeni_p[ic.reshape(-1).astype(bool)]
        icerde = ((ic_noktalar[:, 0] >= 0) & (ic_noktalar[:, 0] < w)
                  & (ic_noktalar[:, 1] >= 0) & (ic_noktalar[:, 1] < h))
        return A, ic_noktalar[icerde]
