"""
İhlal kuralları motoru.

Her karede takip edilen araçların referans koordinatlarındaki konumunu alır,
araç başına kısa bir konum geçmişi tutar ve bölge kurallarını değerlendirir.

Hız ölçeği: piksel değil "araç boyu / saniye". Drone yüksekliği değiştikçe
piksel ölçeği değişir; araç boyuna bölmek eşikleri yükseklikten bağımsız
yapar (1 boy/s ≈ bir otomobil için 4-5 m/s ≈ 15 km/s).

Kural kaynakları (birlikte veya ayrı kullanılabilir):
  - elle çizilmiş bölgeler (bolgeler.py, bolge_ciz.py)
  - segmentasyon modelinin her videoda bulduğu sahne alanları (sahne.py)
  - videodaki trafikten öğrenilen akış yönü (akis.py) — ters yön için

Kurallar (koşul en az belirtilen süre boyunca kesintisiz sağlanmalı):
  ters_yon       : bölge içinde, hareketli ve hareket yönü izin verilen
                   yönle 120°'den fazla açı yapıyor
  yasak_park     : bölge içinde ve duruyor, süre >= bölgenin sure_s değeri
  emniyet_seridi : bölge içinde ve hareketli
  yasak_bolge    : bölge içinde

Her (araç, bölge) çifti için ihlal yalnızca bir kez raporlanır.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .bolgeler import Bolge


@dataclass
class KuralAyarlari:
    hiz_penceresi_s: float = 0.6     # hız bu süre önceki konuma göre ölçülür
    hareketli_esik: float = 0.5      # boy/s; üstü "hareketli"
    duran_esik: float = 0.15         # boy/s; altı "duruyor"
    ters_yon_cos: float = -0.5       # cos(120°); altı ters yön
    ters_yon_min_s: float = 1.0
    emniyet_min_s: float = 1.0
    yasak_bolge_min_s: float = 0.5
    refuj_max_trafik: int = 1        # hücresinden bundan fazla başka araç geçen yer refüj sayılmaz
    yol_min_trafik: int = 3          # hücresinden en az bu kadar başka araç geçen yer işlek yoldur
    yoldan_gelis_s: float = 3.0      # refüj ihlali için araç bu kadar önce işlek yolda olmalı
    park_varsayilan_s: float = 5.0
    tolerans_s: float = 0.5          # koşulun bu kadar kısa bozulması süreyi sıfırlamaz
    iz_zaman_asimi_s: float = 3.0    # bu kadar görülmeyen iz silinir
    # Sabit kamerada park ihlali için aracın gelip durduğu görülmelidir. Kayıt boyunca hiç
    # kıpırdamayan araç için ihlal anı bilinmez; ayrıca yüksekten bakışta yol kenarına dizili
    # park etmiş araçlar zebra desenine benzeyip geçit sanılıyor (Kompozitorov: 18 yanlış ihlal).
    park_hareket_sart: bool = False


@dataclass
class Iz:
    """Takipçiden gelen tek bir aracın bu kare bilgisi."""
    iz_id: int
    kutu: tuple[float, float, float, float]   # mevcut karede x1, y1, x2, y2
    merkez_ref: tuple[float, float]            # referans koordinatlarında merkez
    boy_ref: float                             # referans koordinatlarında kutu köşegeni
    sinif: str = "arac"
    kenarda: bool = False   # kutu görüntü kenarına değiyor: araç kısmen görünür,
                            # merkezi güvenilmez -> hız/yön hesabına katılmaz
    guven: float = 1.0      # tespit modelinin bu karedeki güven puanı (0-1)


@dataclass
class Ihlal:
    tur: str
    bolge: str
    iz_id: int
    sinif: str
    zaman_s: float
    kare: str
    kutu: tuple[float, float, float, float]


@dataclass
class _IzGecmisi:
    # (t, x, y, boy); 30 FPS'te ~8 sn — şerit geçiş penceresi (3 sn) sığmalı
    konumlar: deque = field(default_factory=lambda: deque(maxlen=256))
    son_gorulme: float = 0.0
    hareket_etti: bool = False   # iz en az bir kez "hareketli" görüldü


class IhlalMotoru:

    def __init__(self, bolgeler: list[Bolge] | None = None, ayarlar: KuralAyarlari | None = None,
                 akis=None, sahne=None, sahne_kurallari: dict[str, str] | None = None,
                 serit=None):
        """
        bolgeler        : elle çizilmiş bölgeler (isteğe bağlı)
        akis            : AkisHaritasi — ters yönü trafikten öğrenir (isteğe bağlı)
        serit           : SeritIzleyici — sürekli çizgi geçişi (isteğe bağlı)
        sahne           : .sinif(nokta_ref) -> str|None sağlayan nesne, ör. SahneModeli
        sahne_kurallari : sahne sınıfı -> ihlal türü eşlemesi
        """
        self.bolgeler = bolgeler or []
        self.ayarlar = ayarlar or KuralAyarlari()
        self.akis = akis
        self.sahne = sahne
        self.serit = serit
        if sahne_kurallari is None:
            from .sahne import SAHNE_KURALLARI
            sahne_kurallari = SAHNE_KURALLARI
        self.sahne_kurallari = sahne_kurallari
        self._raporlanan_tur: set[tuple[int, str]] = set()
        self._gecmis: dict[int, _IzGecmisi] = {}
        self._baslangic: dict[tuple[int, str], float] = {}   # koşulun sağlanmaya başladığı an
        self._son_dogru: dict[tuple[int, str], float] = {}   # koşulun en son sağlandığı an
        self._raporlanan: set[tuple[int, str]] = set()
        self._yolda_son: dict[int, float] = {}               # iz_id -> işlek yolda en son görüldüğü an
        self.ihlalli_izler: dict[int, list[str]] = {}         # iz_id -> ihlal türleri

    # ------------------------------------------------------------------

    def guncelle(self, t: float, kare: str, izler: list[Iz]) -> list[Ihlal]:
        """Bir karenin izlerini işler, bu karede yeni oluşan ihlalleri döndürür."""
        yeni = []
        for iz in izler:
            g = self._gecmis.setdefault(iz.iz_id, _IzGecmisi())
            g.son_gorulme = t
            if iz.kenarda:
                # Kısmen görünen aracın kutu merkezi, görünen kısım değiştikçe
                # kayar; bu sahte hareket ters yön alarmı üretmesin.
                g.konumlar.clear()
                continue
            g.konumlar.append((t, iz.merkez_ref[0], iz.merkez_ref[1], iz.boy_ref))

            hiz = self._hiz(g, t)
            if hiz is not None and hiz[0] >= self.ayarlar.hareketli_esik:
                g.hareket_etti = True
            if self.akis is not None and hiz is not None and hiz[0] >= self.ayarlar.hareketli_esik:
                self.akis.ogren(iz.iz_id, iz.merkez_ref, hiz[1], iz.boy_ref, t)
            if self.akis is not None:
                n = self.akis.trafik(iz.merkez_ref, iz.iz_id, t)
                if n is not None and n >= self.ayarlar.yol_min_trafik:
                    self._yolda_son[iz.iz_id] = t

            if (self.serit is not None and hiz is not None and hiz[0] >= self.ayarlar.hareketli_esik
                    and (iz.iz_id, "serit_ihlali") not in self._raporlanan_tur):
                eski = self._eski_konum(g, t - self.serit.ayarlar.gecis_penceresi_s, t)
                t0 = t - self.serit.ayarlar.gecis_penceresi_s
                yol = [(k[1], k[2]) for k in g.konumlar if k[0] >= t0 - 1e-6]
                if eski is not None and self.serit.gecis(eski, iz.merkez_ref, iz.boy_ref, yol=yol):
                    self._raporlanan_tur.add((iz.iz_id, "serit_ihlali"))
                    self.ihlalli_izler.setdefault(iz.iz_id, []).append("serit_ihlali")
                    yeni.append(Ihlal("serit_ihlali", "serit", iz.iz_id, iz.sinif, t, kare, iz.kutu))

            for ad, tur, icinde, yon, sure in self._adaylar(iz, t):
                kosul = self._kosul(tur, icinde, yon, hiz)
                if kosul and tur == "yasak_park" and self.ayarlar.park_hareket_sart and not g.hareket_etti:
                    kosul = False
                if kosul is None:
                    continue   # henüz karar verilemiyor (hız geçmişi yetersiz)
                anahtar = (iz.iz_id, ad)
                if not kosul:
                    # Tek karelik titremeler (kutu kayması, kısa hız sıçraması)
                    # süreyi sıfırlamasın: ancak tolerans aşılırsa sıfırla.
                    son = self._son_dogru.get(anahtar)
                    if son is None or t - son > self.ayarlar.tolerans_s:
                        self._baslangic.pop(anahtar, None)
                        self._son_dogru.pop(anahtar, None)
                    continue
                self._son_dogru[anahtar] = t
                bas = self._baslangic.setdefault(anahtar, t)
                if t - bas >= self._min_sure(tur, sure) and not self._raporlandi_mi(iz.iz_id, ad, tur):
                    self._raporlanan.add(anahtar)
                    self._raporlanan_tur.add((iz.iz_id, tur))
                    self.ihlalli_izler.setdefault(iz.iz_id, []).append(tur)
                    yeni.append(Ihlal(tur, ad, iz.iz_id, iz.sinif, t, kare, iz.kutu))

        self._temizle(t)
        return yeni

    def sahne_degisti(self):
        """
        Kamera hareketi kestirilemediğinde (sahne kesmesi, bulanık kare)
        referans koordinatları süreksizleşir: konum geçmişleri ve öğrenilmiş
        akış geçersiz olur. Raporlanmış ihlaller korunur.
        """
        self._gecmis.clear()
        self._baslangic.clear()
        self._son_dogru.clear()
        if self.akis is not None:
            self.akis.sifirla()
        if self.serit is not None:
            self.serit.sifirla()

    @staticmethod
    def _eski_konum(g: _IzGecmisi, t_hedef: float, t: float, min_gecmis_s: float = 1.0):
        """
        t_hedef anındaki (veya sonraki ilk) kayıtlı konum. Geçmiş t_hedef'e kadar
        uzanmıyorsa en eski konum kullanılır — hızlı ilerleyen drone'da araçlar
        çoğu zaman 1-3 sn görünür ve tam pencere hiç dolmaz. Geçmiş min_gecmis_s'den
        kısaysa karar verilmez (None).
        """
        if not g.konumlar or t - g.konumlar[0][0] < min_gecmis_s:
            return None
        for k in g.konumlar:
            if k[0] >= t_hedef:
                return (k[1], k[2])
        return None

    def hiz(self, iz_id: int, t: float):
        """Dışarıdan (ör. ekranda göstermek için) iz hızını sorgular."""
        g = self._gecmis.get(iz_id)
        return self._hiz(g, t) if g else None

    # ------------------------------------------------------------------

    def _hiz(self, g: _IzGecmisi, t: float):
        """(boy/s cinsinden hız, birim yön vektörü) ya da yetersiz geçmişte None."""
        a = self.ayarlar
        konumlar = g.konumlar
        if len(konumlar) < 2:
            return None
        eski = None
        for k in konumlar:
            if k[0] >= t - a.hiz_penceresi_s:
                eski = k
                break
        son = konumlar[-1]
        if eski is None or eski is son:
            return None
        dt = son[0] - eski[0]
        if dt < a.hiz_penceresi_s * 0.5:
            return None
        d = np.array([son[1] - eski[1], son[2] - eski[2]])
        boy = float(np.median([k[3] for k in konumlar])) or 1.0
        mesafe = float(np.linalg.norm(d))
        hiz = mesafe / boy / dt
        yon = d / mesafe if mesafe > 1e-9 else np.zeros(2)
        return hiz, yon

    def _adaylar(self, iz: Iz, t: float):
        """
        Bu araç için değerlendirilecek kurallar: (ad, tur, icinde, yon, sure).
        Üç kaynak birleşir: elle çizilmiş bölgeler, segmentasyon modelinin
        bulduğu sahne alanları ve öğrenilmiş trafik akışı.
        """
        p = iz.merkez_ref
        for b in self.bolgeler:
            yield b.ad, b.tur, b.icinde_mi(p), b.yon, b.sure_s
        if self.sahne is not None:
            sinif = self.sahne.sinif(p)
            for sahne_sinifi, tur in self.sahne_kurallari.items():
                icinde = sinif == sahne_sinifi and self._trafikle_uyumlu(tur, p, iz.iz_id, t)
                yield f"model:{sahne_sinifi}", tur, icinde, None, None
        if self.akis is not None:
            beklenen = self.akis.beklenen_yon(p, iz.iz_id, t)
            yield "akis", "ters_yon", beklenen is not None, beklenen, None

    def _trafikle_uyumlu(self, tur: str, p, iz_id: int, t: float) -> bool:
        """
        Sahne modelinin alanını trafikle sınar (drone görüntüsünde modeller yanılabiliyor):
          yasak_bolge : diğer araçların olağan geçtiği hücre refüj olamaz (model yolu
                        refüj sanmış); araç da kısa süre önce işlek yolda olmalı (otopark ve
                        yan sokakta duran araçlar, "araç girilemez alan" diye öğrenen modelde
                        refüjde sanılıyordu). Akış öğrenilmeden karar verilmez.
          yasak_park  : çevresinden hiç araç geçmeyen alan yol değildir (çatıdaki
                        zebra benzeri desen). Akış öğrenilmeden alan kabul edilir.
        """
        if self.akis is None:
            return True
        a = self.ayarlar
        if tur == "yasak_bolge":
            n = self.akis.trafik(p, iz_id, t)
            yolda = self._yolda_son.get(iz_id)
            return (n is not None and n <= a.refuj_max_trafik
                    and yolda is not None and t - yolda <= a.yoldan_gelis_s)
        if tur == "yasak_park":
            n = self.akis.trafik(p, iz_id, t, komsu=1)
            return n is None or n >= 1
        return True

    def _kosul(self, tur: str, icinde: bool, yon, hiz) -> bool | None:
        a = self.ayarlar
        if tur == "yasak_bolge":
            return icinde
        if not icinde:
            return False
        if hiz is None:
            return None
        h, hareket_yonu = hiz
        if tur == "ters_yon":
            return h >= a.hareketli_esik and float(np.dot(hareket_yonu, yon)) <= a.ters_yon_cos
        if tur == "emniyet_seridi":
            return h >= a.hareketli_esik
        if tur == "yasak_park":
            return h <= a.duran_esik
        return False

    def _min_sure(self, tur: str, sure: float | None) -> float:
        a = self.ayarlar
        return {
            "ters_yon": a.ters_yon_min_s,
            "emniyet_seridi": a.emniyet_min_s,
            "yasak_bolge": a.yasak_bolge_min_s,
            "yasak_park": sure if sure is not None else a.park_varsayilan_s,
        }[tur]

    def _raporlandi_mi(self, iz_id: int, ad: str, tur: str) -> bool:
        # Aynı araç aynı ihlal türünden bir kez raporlanır: ör. hem elle çizilmiş
        # ters yön bölgesi hem öğrenilmiş akış aynı aracı yakalarsa çift kayıt olmaz.
        return (iz_id, ad) in self._raporlanan or (iz_id, tur) in self._raporlanan_tur

    def _temizle(self, t: float):
        eski = [i for i, g in self._gecmis.items()
                if t - g.son_gorulme > self.ayarlar.iz_zaman_asimi_s]
        for i in eski:
            del self._gecmis[i]
            self._yolda_son.pop(i, None)
            for anahtar in [k for k in self._baslangic if k[0] == i]:
                del self._baslangic[anahtar]
            for anahtar in [k for k in self._son_dogru if k[0] == i]:
                del self._son_dogru[anahtar]
