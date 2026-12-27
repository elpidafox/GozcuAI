"""
Yaya geçidi dışından karşıya geçen yaya (yalnızca sabit kamera / MOBESE).

Yolun nerede olduğu elle çizilmez: araçların üzerinden geçtiği pikseller yoldur.
Her aracın kutusunun alt kısmı (yere değdiği bölge) kaba bir ızgaraya işlenir; bir
hücre en az yol_min_arac FARKLI araç tarafından örtüldüyse yoldur. Kutular kullanıldığı
için perspektife uyar: uzakta küçük araçlar küçük alan örter (akis.py'nin sabit boyutlu
hücreleri uzakta kaldırımı da yola katıyordu). Bir yaya, ayağının bastığı yer yolsa ve
orası yaya geçidi değilse "yolda" sayılır; bu durum yaya_min_s boyunca sürerse ihlaldir.

Ayrıntılar:
  - Konum olarak kutunun alt orta noktası (ayak) alınır: eğik bakışta kutu merkezi
    yayanın gövdesidir ve kaldırımdaki yaya yolun üstünde görünebilir.
  - Yol haritası henüz yeterince araç görmediyse (videonun başı) karar verilmez.
  - Yaya geçidi alanı sahne modelinden gelir (yerden çekilmiş verilerle eğitilen
    yaya_gecidi.pt + zebra doğrulaması); geçit bulunamazsa her yol hücresi geçit dışıdır.
"""

from __future__ import annotations

from dataclasses import dataclass

from .kurallar import Ihlal, Iz


@dataclass
class YayaAyarlari:
    hucre_px: int = 16            # yol haritası ızgarası (kare pikseli)
    taban_orani: float = 0.4      # araç kutusunun yere değen alt kısmı
    yol_min_arac: int = 3         # hücreyi en az bu kadar farklı araç örttüyse yol
    yol_min_guven: float = 0.5    # yol haritasına yalnızca bu güvenin üstündeki araçlar işlenir:
                                  # düşük güvenli yanlış 'araç' kutuları (trafik dubası 0,2-0,3)
                                  # kaldırımı yol yapıyordu (Montreal, iki modelli tespit)
    yol_min_hareket_boy: float = 0.5  # araç, boyunun bu katı kadar yer değiştirmeden yola işlenmez
    min_toplam_arac: int = 15     # harita bu kadar araç görmeden karar verilmez
    yaya_min_s: float = 1.0       # yolda geçit dışında en az bu kadar kalmalı
    tolerans_s: float = 0.5       # koşulun bu kadar kısa bozulması süreyi sıfırlamaz
    min_hareket_boy: float = 0.5  # yolda geçirdiği sürede ayağı en az bu kadar boy (kutu
                                  # yüksekliği) yer değiştirmeli: karşıya geçen yaya yürür;
                                  # kaldırım babası / dubası 'insan' sanılırsa hiç kıpırdamaz
                                  # (Karol Majek 4K videosunda baba %77 güvenle insan sanıldı)


TUR = "yaya_gecit_disi"


class YolHaritasi:
    """Araç kutularının taban bölgelerinden öğrenilen yol ızgarası (farklı araç sayısı)."""

    def __init__(self, ayarlar: YayaAyarlari):
        self.a = ayarlar
        self.sayim: dict[tuple[int, int], int] = {}
        self._gorulen: dict[int, set] = {}   # iz_id -> örttüğü hücreler
        self._ilk: dict[int, tuple[float, float]] = {}   # iz_id -> ilk görüldüğü merkez

    def ekle(self, iz: Iz):
        # Yol, araçların GİTTİĞİ yerdir: hiç kıpırdamayan araç (otoparkta park etmiş) yol
        # sayılmaz. Kompozitorov kavşağında otopark yol sayıldığı için oradaki yanlış geçit
        # alanı elenmedi ve park etmiş araçlar "geçitte park" ihlali oldu (12.11).
        ilk = self._ilk.setdefault(iz.iz_id, iz.merkez_ref)
        if iz.iz_id not in self._gorulen:
            yer = ((iz.merkez_ref[0] - ilk[0]) ** 2 + (iz.merkez_ref[1] - ilk[1]) ** 2) ** 0.5
            if yer < self.a.yol_min_hareket_boy * iz.boy_ref:
                return
        x1, y1, x2, y2 = iz.kutu
        y0 = y2 - (y2 - y1) * self.a.taban_orani
        h = self.a.hucre_px
        gorulen = self._gorulen.setdefault(iz.iz_id, set())
        for i in range(int(x1 // h), int(x2 // h) + 1):
            for j in range(int(y0 // h), int(y2 // h) + 1):
                if (i, j) not in gorulen:
                    gorulen.add((i, j))
                    self.sayim[(i, j)] = self.sayim.get((i, j), 0) + 1

    def maske(self, yukseklik: int, genislik: int, olcek: float = 1.0,
              min_arac: int | None = None, genislet: float = 0.0, min_toplam: int | None = None,
              genislet_yukari: float | None = None):
        """
        Yol hücrelerinin maskesi (uint8, 0/255), kare boyutunun 1/olcek'i çözünürlükte.
        Harita henüz olgun değilse None. (Sahne modeli yol dışındaki yanlış yaya geçidi
        alanlarını bununla eler.) min_arac: hücreyi yol saymak için araç sayısı (varsayılan
        yol_min_arac); genislet: maske, genişliğin bu oranı kadar her yöne büyütülür;
        genislet_yukari: görüntüde yukarı doğru pay (varsayılan genislet ile aynı);
        min_toplam: haritanın olgun sayılması için araç sayısı (varsayılan min_toplam_arac).
        """
        import numpy as np
        if len(self._gorulen) < (self.a.min_toplam_arac if min_toplam is None else min_toplam):
            return None
        m = np.zeros((yukseklik, genislik), np.uint8)
        h = self.a.hucre_px / olcek
        for (i, j), n in self.sayim.items():
            if n >= (min_arac or self.a.yol_min_arac) and i >= 0 and j >= 0:
                m[int(j * h):int((j + 1) * h) + 1, int(i * h):int((i + 1) * h) + 1] = 255
        if genislet > 0:
            import cv2
            # Görüntüde yolun üstünde kalan şey bina, ağaç ya da gökyüzüdür; kameraya yakın
            # yer ise yolun altında kalır. Bu yüzden pay yukarı doğru ayrıca kısılabilir.
            yan = max(1, int(genislik * genislet))
            yukari = yan if genislet_yukari is None else int(genislik * genislet_yukari)
            m = cv2.dilate(m, np.ones((yan + yukari + 1, 2 * yan + 1), np.uint8), anchor=(yan, yan))
        return m

    def yol_mu(self, p) -> bool | None:
        if len(self._gorulen) < self.a.min_toplam_arac:
            return None
        h = self.a.hucre_px
        i, j = int(p[0] // h), int(p[1] // h)
        # Kenardaki hücreler (yol ile kaldırım sınırı) sayılmaz: komşuların hepsi de yol olmalı
        return all(self.sayim.get((i + di, j + dj), 0) >= self.a.yol_min_arac
                   for di in (-1, 0, 1) for dj in (-1, 0, 1))


class YayaDenetimi:

    def __init__(self, sahne=None, ayarlar: YayaAyarlari | None = None):
        self.sahne = sahne
        self.ayarlar = ayarlar or YayaAyarlari()
        self.yol = YolHaritasi(self.ayarlar)
        self._baslangic: dict[int, float] = {}
        self._son_dogru: dict[int, float] = {}
        self._ilk_ayak: dict[int, tuple[float, float]] = {}
        self.ihlalli_izler: dict[int, list[str]] = {}

    def sahne_degisti(self):
        """Kamera görüntüsü değişti: öğrenilen yol ve süren yaya sayaçları geçersiz."""
        self.yol = YolHaritasi(self.ayarlar)
        self._baslangic.clear()
        self._son_dogru.clear()
        self._ilk_ayak.clear()

    @staticmethod
    def ayak(iz: Iz):
        """Ayak noktası: kutunun alt ortası (sabit kamerada kare = referans koordinatı)."""
        x1, y1, x2, y2 = iz.kutu
        return (x1 + x2) / 2, y2

    def _yolda_gecit_disi(self, iz: Iz) -> bool:
        p = self.ayak(iz)
        if not self.yol.yol_mu(p):
            return False
        return self.sahne is None or self.sahne.sinif(p) != "yaya_gecidi"

    def guncelle(self, t: float, kare: str, insanlar: list[Iz], araclar: list[Iz] = ()) -> list[Ihlal]:
        for iz in araclar:
            if not iz.kenarda and iz.guven >= self.ayarlar.yol_min_guven:
                self.yol.ekle(iz)
        yeni = []
        for iz in insanlar:
            i = iz.iz_id
            if i in self.ihlalli_izler or iz.kenarda:
                continue
            if not self._yolda_gecit_disi(iz):
                son = self._son_dogru.get(i)
                if son is None or t - son > self.ayarlar.tolerans_s:
                    self._baslangic.pop(i, None)
                    self._son_dogru.pop(i, None)
                    self._ilk_ayak.pop(i, None)
                continue
            self._son_dogru[i] = t
            ilk = self._ilk_ayak.setdefault(i, self.ayak(iz))
            p = self.ayak(iz)
            boy = max(iz.kutu[3] - iz.kutu[1], 1.0)
            hareket = ((p[0] - ilk[0]) ** 2 + (p[1] - ilk[1]) ** 2) ** 0.5 / boy
            if (t - self._baslangic.setdefault(i, t) >= self.ayarlar.yaya_min_s
                    and hareket >= self.ayarlar.min_hareket_boy):
                self.ihlalli_izler[i] = [TUR]
                yeni.append(Ihlal(TUR, "yol", i, iz.sinif, t, kare, iz.kutu))
        return yeni
