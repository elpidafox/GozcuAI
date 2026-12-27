"""
Kırmızı ışık ihlali (sabit kamera / MOBESE), elle çizgi çizmeden.

1. Işık durumu: trafik lambaları hazır COCO modeliyle ("traffic light") bulunur, her
   lambanın rengi kutunun içindeki parlak ve doygun piksellerin tonundan okunur.
   Görünen lambalar kırmızı ve hiçbiri yeşil değilse durum "kırmızı"dır; karışık
   (bir lamba kırmızı, biri yeşil) ise karar verilmez. Kameraya bakan lambayı, kameranın
   tarafından gelip lambaya doğru (görüntüde yukarı) giden sürücüler görür; bu yüzden kural
   yalnızca bu yöndeki trafiğe uygulanır. Yandan geçen ve kameraya doğru gelen trafiğin
   lambaları kameraya bakmaz, rengi okunamaz (03.11 denemesi: yandan geçen trafik
   kuyruğundan çizgi öğrenilip 27 yanlış ihlal üretiliyordu).
2. Durma çizgisi trafikten öğrenilir: kırmızıda duran araçların, durmadan önceki
   hareket yönü boyunca en öndeki konumu o yönün durma çizgisidir.
3. Kırmızı en az kirmizi_min_s sürerken, aynı yönde hareket eden bir araç bu çizgiyi
   araç boyunun bir kısmı kadar aşarsa ihlaldir (sarıda geçenler sayılmaz).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .kurallar import Ihlal, Iz

TUR = "kirmizi_isik"


# ---------------------------------------------------------------- ışık rengi

@dataclass
class RenkAyarlari:
    min_parlaklik: int = 140
    min_doygunluk: int = 90
    min_oran: float = 0.02         # yanan lamba piksellerinin kutu alanına oranı
    min_piksel: int = 4


def lamba_rengi(kirpinti: np.ndarray, a: RenkAyarlari | None = None) -> str | None:
    """Lamba kutusu -> 'kirmizi' | 'sari' | 'yesil' | None (sönük / okunamadı)."""
    a = a or RenkAyarlari()
    if kirpinti is None or kirpinti.size == 0:
        return None
    hsv = cv2.cvtColor(kirpinti, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yanan = (v >= a.min_parlaklik) & (s >= a.min_doygunluk)
    sayilar = {
        # LED kırmızısı kamerada turuncuya kayabiliyor (Chiang Mai: ton 11-14)
        "kirmizi": int(np.count_nonzero(yanan & ((h <= 14) | (h >= 165)))),
        "sari": int(np.count_nonzero(yanan & (h > 16) & (h <= 35))),
        "yesil": int(np.count_nonzero(yanan & (h >= 40) & (h <= 100))),
    }
    renk, n = max(sayilar.items(), key=lambda x: x[1])
    if n < max(a.min_piksel, a.min_oran * h.size):
        return None
    if renk == "sari":
        # Aşırı parlak kırmızı lambanın çekirdeği sarı tonda görünür (Chiang Mai: ton 25-35).
        # Dikey lambada yanan bölüm üst üçte birdeyse lamba kırmızıdır.
        yk, xk = h.shape
        if yk >= 1.5 * xk:
            ys = np.nonzero(yanan)[0]
            if ys.mean() < yk / 3:
                return "kirmizi"
    return renk


@dataclass
class IsikAyarlari:
    aralik: int = 3                # lambalar kaç karede bir aranır
    conf: float = 0.25
    imgsz: int = 1280
    kirmizi_min_s: float = 1.0     # kırmızı bu kadar sürmeden ihlal yazılmaz (sarıdan geçiş)
    durum_tolerans_s: float = 0.6  # lamba bir iki karede okunamazsa durum korunur
    # Yanıp sönen (flaşör / arızalı) ışık kırmızı sayılmaz: bu sürede kırmızı en az bu kadar kez
    # yeniden başladıysa ışık yanıp sönüyordur. Kompozitorov yaz videosunda arızalı lambalar
    # kırmızı+sarı birlikte ~1 sn aralıkla yanıp sönüyordu, yandığı anlarda geçen araç ihlal aldı.
    flasor_pencere_s: float = 12.0
    flasor_min_baslangic: int = 3


class IsikDurumu:
    """Karedeki lambaları bulur ve genel durumu ('kirmizi' / 'yesil' / None) tutar."""

    TRAFIK_LAMBASI = 9   # COCO sınıf numarası

    def __init__(self, model_yolu: str | None = "yolo26s.pt", cihaz: str = "cuda",
                 ayarlar: IsikAyarlari | None = None):
        # model_yolu None: lamba kutuları dışarıdan verilir (guncelle(kutular=...)). Sabit
        # kamerada araç tespitindeki COCO modeli lambaları da bulur; aynı modeli ikinci kez
        # çalıştırmaya gerek kalmaz.
        self.model = None
        if model_yolu is not None:
            from .cikarim import model_yukle
            self.model = model_yukle(model_yolu)
        self.cihaz = cihaz
        self.ayarlar = ayarlar or IsikAyarlari()
        self.lambalar: list[tuple[tuple[int, int, int, int], str | None]] = []
        self.durum: str | None = None
        self.kirmizi_basi: float | None = None   # kesintisiz kırmızının başladığı an
        self._son_kesin: float = -1e9
        self._sayac = 0
        self._kutular = []
        # Durum değişimleri (t, durum): çalıştırma sonunda özet ve sınama için
        self.gecmis: list[tuple[float, str | None]] = []
        # Benzetim: bu zaman aralıklarında durum lambadan bağımsız 'kirmizi' sayılır
        # (gerçek ihlal içeren video yokken kural zincirini gerçek görüntüde sınamak için)
        self.benzetim: list[tuple[float, float]] = []
        self.benzetimde = False
        self._kirmizi_baslari: deque = deque(maxlen=16)   # kırmızının başladığı anlar

    def guncelle(self, kare: np.ndarray, t: float, kutular: list | None = None):
        """kutular: bu karede başka bir modelin bulduğu lamba kutuları [(x1, y1, x2, y2)]."""
        if kutular is not None:
            self._kutular = [tuple(int(v) for v in k) for k in kutular]
        elif self.model is not None and self._sayac % self.ayarlar.aralik == 0:
            r = self.model.predict(kare, classes=[self.TRAFIK_LAMBASI], conf=self.ayarlar.conf,
                                   imgsz=self.ayarlar.imgsz, device=self.cihaz,
                                   half=(self.cihaz == "cuda"), verbose=False)[0]
            self._kutular = [tuple(int(v) for v in b) for b in r.boxes.xyxy.cpu().numpy()]
        self._sayac += 1
        self.lambalar = [(k, lamba_rengi(kare[k[1]:k[3], k[0]:k[2]])) for k in self._kutular]
        self._durumu_guncelle([r for _, r in self.lambalar if r], t)

    def _durumu_guncelle(self, renkler: list[str], t: float):
        kirmizi, yesil = "kirmizi" in renkler, "yesil" in renkler
        yeni = "kirmizi" if kirmizi and not yesil else "yesil" if yesil and not kirmizi else None
        if yeni is None and renkler and not (kirmizi and yesil):
            yeni = "sari"
        self.benzetimde = any(b <= t <= s for b, s in self.benzetim)
        if self.benzetimde:
            yeni = "kirmizi"
        if yeni is None and t - self._son_kesin <= self.ayarlar.durum_tolerans_s:
            return   # lamba bu karede okunamadı: kısa süre önceki durum geçerli
        if yeni is not None:
            self._son_kesin = t
        if yeni == "kirmizi" and self.durum != "kirmizi":
            self.kirmizi_basi = t
            self.__dict__.setdefault("_kirmizi_baslari", deque(maxlen=16)).append(t)
        if yeni != "kirmizi":
            self.kirmizi_basi = None
        if yeni != self.durum or not self.gecmis:
            self.gecmis.append((t, yeni))
        self.durum = yeni

    def ozet(self, t_son: float) -> dict[str, float]:
        """Durum başına toplam süre (s); None anahtarı 'okunamadı'."""
        sureler: dict = {}
        for (t0, d), (t1, _) in zip(self.gecmis, self.gecmis[1:] + [(t_son, None)]):
            sureler[d] = sureler.get(d, 0.0) + max(0.0, t1 - t0)
        return sureler

    def flasor(self, t: float) -> bool:
        """Işık yanıp sönüyor mu (son pencerede kırmızı birkaç kez yeniden başladı)?"""
        if getattr(self, "benzetimde", False):
            return False
        a = self.ayarlar
        return sum(1 for b in getattr(self, "_kirmizi_baslari", ()) if t - b <= a.flasor_pencere_s) >= a.flasor_min_baslangic

    def kirmizi_suresi(self, t: float) -> float:
        if self.kirmizi_basi is None or self.flasor(t):
            return 0.0
        return t - self.kirmizi_basi


# ---------------------------------------------------------------- durma çizgisi

@dataclass
class CizgiAyarlari:
    hareketli_esik: float = 0.5    # boy/s
    duran_esik: float = 0.15       # boy/s
    hiz_penceresi_s: float = 1.0
    yon_cos: float = 0.8           # aynı yön sayılmak için (≈ 37°)
    min_duran: int = 2             # çizgi için bu yönde en az bu kadar duran araç
    asma_boy: float = 0.5          # çizgi bu kadar araç boyu aşılırsa ihlal
    yan_pay_boy: float = 1.0       # çizginin yanlara uzantısı (araç boyu)
    yukari_min: float = 0.5        # yönetilen trafik: birim yönün görüntüde yukarı bileşeni (≈ 60°)
    min_guven: float = 0.5         # düşük güvenli tespitler (uzak, belirsiz; araç sanılan yaya)
                                   # ne çizgi öğretir ne ihlal alır
    # Kalkış ihlali: kırmızıda durup bekleyen araç, ışık hâlâ kırmızıyken kalkıp gider. Durma
    # çizgisi gerekmez (çizgi, başka araçlar durdukça öğrenilir; kısa kayıtta öğrenilemez).
    # Kompozitorov 2016: araç 2,7 sn bekledi, kırmızıda kalkıp ~10 boy gitti ve kaza yaptı;
    # arkasındaki araç kuyrukta 1,3 boy ilerleyip yine durdu (ihlal değil).
    kalkis_bekleme_s: float = 1.0  # kırmızıda en az bu kadar durmuş olmalı
    kalkis_min_boy: float = 3.0    # bekleme yerinden bu kadar araç boyu uzaklaşırsa ihlal
    kalkis_yukari_min: float = 0.35   # gidiş yönünün görüntüde yukarı bileşeni


@dataclass
class _Arac:
    konumlar: deque = field(default_factory=lambda: deque(maxlen=64))   # (t, x, y, boy)
    yon: np.ndarray | None = None        # en son hareketli olduğu andaki birim yön
    durdu: bool = False
    bekleme_basi: float | None = None    # kırmızıda durmaya başladığı an
    bekleme_yeri: np.ndarray | None = None   # kırmızıda yeterince beklediği yer (yoksa None)


@dataclass
class DurmaCizgisi:
    yon: np.ndarray        # trafiğin akış yönü (birim)
    konum: float           # yon boyunca durma çizgisinin izdüşümü
    yan_min: float         # çizginin yana doğru kapsadığı aralık (yon'a dik eksende)
    yan_max: float
    duranlar: list = field(default_factory=list)   # (yon, nokta, boy)

    def ciz_uclari(self):
        dik = np.array([-self.yon[1], self.yon[0]])
        return self.yon * self.konum + dik * self.yan_min, self.yon * self.konum + dik * self.yan_max


class KirmiziIsikDenetimi:

    def __init__(self, isik, ayarlar: CizgiAyarlari | None = None):
        self.isik = isik
        self.ayarlar = ayarlar or CizgiAyarlari()
        self._araclar: dict[int, _Arac] = {}
        self.cizgiler: list[DurmaCizgisi] = []
        self.ihlalli_izler: dict[int, list[str]] = {}

    def sahne_degisti(self):
        """Kamera görüntüsü değişti: öğrenilen durma çizgileri ve araç geçmişi geçersiz."""
        self._araclar.clear()
        self.cizgiler.clear()

    def _hiz(self, g: _Arac, t: float):
        a = self.ayarlar
        eski = next((k for k in g.konumlar if k[0] >= t - a.hiz_penceresi_s), None)
        son = g.konumlar[-1]
        if eski is None or son[0] - eski[0] < a.hiz_penceresi_s * 0.5:
            return None, None
        d = np.array([son[1] - eski[1], son[2] - eski[2]])
        m = float(np.linalg.norm(d))
        return m / son[3] / (son[0] - eski[0]), (d / m if m > 1e-9 else None)

    def _cizgi_ogren(self, yon: np.ndarray, p: np.ndarray, boy: float):
        a = self.ayarlar
        for c in self.cizgiler:
            if float(np.dot(c.yon, yon)) >= a.yon_cos:
                break
        else:
            c = DurmaCizgisi(yon.copy(), 0.0, 0.0, 0.0)
            self.cizgiler.append(c)
        c.duranlar.append((yon, p, boy))
        yonler = np.array([d[0] for d in c.duranlar])
        u = yonler.mean(0)
        c.yon = u / np.linalg.norm(u)
        dik = np.array([-c.yon[1], c.yon[0]])
        noktalar = np.array([d[1] for d in c.duranlar])
        boy_med = float(np.median([d[2] for d in c.duranlar]))
        # En öndeki duran aracın ön ucu ≈ durma çizgisi
        c.konum = float(np.max(noktalar @ c.yon)) + 0.5 * boy_med
        yan = noktalar @ dik
        c.yan_min = float(yan.min()) - a.yan_pay_boy * boy_med
        c.yan_max = float(yan.max()) + a.yan_pay_boy * boy_med

    def _kalkis(self, g: _Arac, iz: Iz, p: np.ndarray, t: float, hiz: float, kirmizi: bool):
        """Kırmızıda bekleyip kırmızı sürerken kalkan araç -> Ihlal ya da None."""
        a = self.ayarlar
        if not kirmizi:
            g.bekleme_basi = g.bekleme_yeri = None   # ışık değişti: kalkış serbest
            return None
        if iz.iz_id in self.ihlalli_izler:
            return None
        if g.bekleme_yeri is None:
            if hiz <= a.duran_esik:
                if g.bekleme_basi is None:
                    g.bekleme_basi = t
                elif t - g.bekleme_basi >= a.kalkis_bekleme_s:
                    g.bekleme_yeri = p.copy()
            else:
                g.bekleme_basi = None
            return None
        d = p - g.bekleme_yeri
        yol = float(np.linalg.norm(d))
        if hiz <= a.duran_esik:
            if yol < 0.5 * iz.boy_ref:
                return None
            g.bekleme_yeri = p.copy()   # kuyrukta biraz ilerleyip yine durdu: yeni bekleme yeri
            return None
        if (yol < a.kalkis_min_boy * iz.boy_ref or hiz < a.hareketli_esik
                or -d[1] / yol < a.kalkis_yukari_min):
            return None
        self.ihlalli_izler[iz.iz_id] = [TUR]
        kaynak = "isik-benzetim" if getattr(self.isik, "benzetimde", False) else "isik-kalkis"
        return Ihlal(TUR, kaynak, iz.iz_id, iz.sinif, t, "", iz.kutu)

    def guncelle(self, t: float, kare: str, izler: list[Iz]) -> list[Ihlal]:
        a = self.ayarlar
        flasor = getattr(self.isik, "flasor", None)
        kirmizi = self.isik.durum == "kirmizi" and not (flasor is not None and flasor(t))
        yeni = []
        for iz in izler:
            if iz.kenarda or iz.guven < a.min_guven:
                continue
            g = self._araclar.setdefault(iz.iz_id, _Arac())
            p = np.array(iz.merkez_ref, float)
            onceki = np.array(g.konumlar[-1][1:3]) if g.konumlar else None
            g.konumlar.append((t, p[0], p[1], iz.boy_ref))
            hiz, yon = self._hiz(g, t)
            if hiz is None:
                continue
            if yon is not None and -yon[1] < a.yukari_min:
                yon = None   # bu yöndeki trafiği kameraya bakan lamba yönetmez
            if hiz >= a.hareketli_esik and yon is not None:
                g.yon, g.durdu = yon, False
            elif hiz >= a.hareketli_esik:
                g.yon = None
            elif hiz <= a.duran_esik and kirmizi and g.yon is not None and not g.durdu:
                g.durdu = True   # kırmızıda duran araç: durma çizgisi bilgisi
                self._cizgi_ogren(g.yon, p, iz.boy_ref)

            ih = self._kalkis(g, iz, p, t, hiz, kirmizi)
            if ih is not None:
                ih.kare = kare
                yeni.append(ih)
                continue

            if (not kirmizi or iz.iz_id in self.ihlalli_izler or onceki is None
                    or self.isik.kirmizi_suresi(t) < self.isik.ayarlar.kirmizi_min_s
                    or hiz < a.hareketli_esik or yon is None):
                continue
            for c in self.cizgiler:
                if len(c.duranlar) < a.min_duran or float(np.dot(yon, c.yon)) < a.yon_cos:
                    continue
                dik = np.array([-c.yon[1], c.yon[0]])
                if not (c.yan_min <= float(p @ dik) <= c.yan_max):
                    continue
                esik = c.konum + a.asma_boy * iz.boy_ref
                if float(onceki @ c.yon) < esik <= float(p @ c.yon):
                    self.ihlalli_izler[iz.iz_id] = [TUR]
                    kaynak = "isik-benzetim" if getattr(self.isik, "benzetimde", False) else "isik"
                    yeni.append(Ihlal(TUR, kaynak, iz.iz_id, iz.sinif, t, kare, iz.kutu))
                    break
        eski = [i for i, g in self._araclar.items() if t - g.konumlar[-1][0] > 5.0]
        for i in eski:
            del self._araclar[i]
        return yeni
