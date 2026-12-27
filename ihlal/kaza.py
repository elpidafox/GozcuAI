"""
Kaza (çarpışma) tespiti: yalnızca sabit kamera.

Kaza bir ihlal kuralı değildir; kayıtlara ayrı bir olay olarak düşer. Görüntüden çarpışmanın
kendisi değil, izlerdeki imzası aranır (Kompozitorov 2016 videosundaki kazadan çıkarıldı):

  1. Temas: hareket halindeki iki aracın kutuları üst üste biner ve yönleri belirgin biçimde
     farklıdır (kavşakta yandan çarpma, karşıdan çarpma). Aynı yöne giden araçlar eğik bakışta
     sürekli üst üste bindiği için (kuyruk, sollama) sayılmaz; arkadan çarpma bu yüzden bulunmaz.
  2. Doğrulama: temastan sonraki birkaç saniye içinde temas noktasının yanında bir araç durur
     ve durmaya devam eder; temas eden iki araçtan hiçbiri yoluna devam edip uzaklaşmaz
     (çarpıp kaçan araç bu yüzden bulunmaz). Eğik bakışta kutuları çakışıp yoluna devam eden araçlar (üst üste
     görünen şeritler) elenir. Çarpışmada takipçi çoğu kez izi kaybedip yeni numara verir; bu
     yüzden duran araç ya temas eden iki izden biri ya da temastan sonra doğmuş bir iz olabilir.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .kurallar import Ihlal, Iz

TUR = "kaza"


@dataclass
class KazaAyarlari:
    hiz_penceresi_s: float = 0.5     # temas öncesi hız bu pencereden hesaplanır
    min_hiz_boy: float = 0.8         # iki araç da en az bu hızla (araç boyu/sn) geliyor olmalı
    min_aci: float = 35.0            # derece; yönler arasındaki en küçük açı
    min_ortusme: float = 0.15        # kutuların kesişimi / küçük kutunun alanı
    dogrulama_s: float = 5.0         # temastan sonra en geç bu sürede duran araç görülmeli
    durma_s: float = 1.5             # araç en az bu kadar süre kıpırdamadan durmalı
    durma_hiz_boy: float = 0.12      # "duruyor" sayılan en yüksek hız (araç boyu/sn)
    yakinlik_boy: float = 1.5        # duran araç temas noktasına bu kadar boy yakın olmalı
    # Yanlış alarm süzgeçleri (yer seviyesindeki kameralarda 12 videoda 5 yanlış alarm çıktı):
    min_guven: float = 0.5           # düşük güvenli kutular (kask, kadraj kenarı) kaza üretmez
    max_boy_orani: float = 1.8       # yakın ve uzak araç üst üste görünür ama boyları çok farklıdır
    max_taban_farki: float = 0.7     # kutu tabanları arasındaki fark / kısa kutunun yüksekliği:
                                     # aynı yerdeki iki aracın tekerlekleri aynı hizadadır
    min_boy_orani: float = 0.04      # kutu köşegeni / kare genişliği: uzaktaki küçük araçlarda
                                     # (yer seviyesi kamerada tek sıra halinde) temas güvenilmez
    uzaklasma_boy: float = 2.0       # temas eden araç bu kadar boy uzaklaşırsa aday düşer
    yeni_iz_payi_s: float = 0.5      # temastan bu kadar önce doğan iz de "yeni" sayılır
    onceki_arac_payi: float = 0.3    # yeni izin yerinde temastan önce başka iz bu kadar boy yakında
                                     # görüldüyse o araç zaten oradaydı (yeniden bulunmuş park aracı)
    onceki_arac_s: float = 1.0       # ... ve orada en az bu kadar süre görülmüş olmalı
    max_dogrulama_boy_orani: float = 2.0   # duran araç temastaki araçtan bu kat küçük/büyükse derinlikte
                                           # başka yerdedir (karşıdan geçip uzaklaşan araç; Tjumen)


@dataclass
class _Gecmis:
    ilk_t: float
    konumlar: deque = field(default_factory=lambda: deque(maxlen=120))   # (t, x, y, boy)


@dataclass(eq=False)   # numpy alanı var: listeden çıkarırken kimlik karşılaştırması gerekir
class _Temas:
    t: float
    nokta: np.ndarray
    boy: float
    izler: tuple[int, int]


def _ortusme(a, b) -> float:
    gen = min(a[2], b[2]) - max(a[0], b[0])
    yuk = min(a[3], b[3]) - max(a[1], b[1])
    if gen <= 0 or yuk <= 0:
        return 0.0
    kucuk = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return gen * yuk / max(kucuk, 1e-9)


class KazaDenetimi:

    def __init__(self, ayarlar: KazaAyarlari | None = None):
        self.ayarlar = ayarlar or KazaAyarlari()
        self._gecmis: dict[int, _Gecmis] = {}
        self._temaslar: list[_Temas] = []
        self._bildirilen: list[np.ndarray] = []
        self.ihlalli_izler: dict[int, list[str]] = {}
        self.kare_genisligi: float | None = None   # verilirse min_boy_orani uygulanır

    def sahne_degisti(self):
        self._gecmis.clear()
        self._temaslar.clear()
        self._bildirilen.clear()      # yeni görüntüde aynı nokta başka yerdir

    def _hiz(self, g: _Gecmis, t: float, pencere: float):
        """(hız [boy/sn], birim yön) ya da (None, None): pencere dolmadıysa."""
        son = g.konumlar[-1]
        eski = next((k for k in g.konumlar if k[0] >= son[0] - pencere - 1e-6), None)
        if eski is None or son[0] - eski[0] < pencere * 0.6:
            return None, None
        d = np.array([son[1] - eski[1], son[2] - eski[2]])
        m = float(np.linalg.norm(d))
        return m / max(son[3], 1e-9) / (son[0] - eski[0]), (d / m if m > 1e-9 else None)

    def _onceden_orada(self, iz: Iz, once_t: float) -> bool:
        """Başka bir iz, once_t'den önce bu izin şimdiki yerinde (araç boyunun durma_tolerans katı) görüldü mü."""
        m = np.array(iz.merkez_ref[:2])
        pay = self.ayarlar.onceki_arac_payi * iz.boy_ref
        for i, g in self._gecmis.items():
            if i == iz.iz_id:
                continue
            # yalnızca oradan geçen araç sayılmaz: orada en az onceki_arac_s boyunca durmuş olmalı
            zamanlar = [k[0] for k in g.konumlar if k[0] < once_t
                        and float(np.linalg.norm(np.array(k[1:3]) - m)) < pay
                        and 0.6 < k[3] / max(iz.boy_ref, 1e-9) < 1.6]
            if zamanlar and zamanlar[-1] - zamanlar[0] >= self.ayarlar.onceki_arac_s:
                return True
        return False

    def guncelle(self, t: float, kare: str, izler: list[Iz]) -> list[Ihlal]:
        a = self.ayarlar
        hizlar = {}
        for iz in izler:
            if iz.kenarda:
                continue
            g = self._gecmis.setdefault(iz.iz_id, _Gecmis(t))
            # temas anındaki kutu bozulur (iki araç tek kutu); hız, bu kareden ÖNCEki konumlardan
            hizlar[iz.iz_id] = self._hiz(g, t, a.hiz_penceresi_s) if g.konumlar else (None, None)
            g.konumlar.append((t, iz.merkez_ref[0], iz.merkez_ref[1], iz.boy_ref))

        # 1) temas adayları
        gorunen = [iz for iz in izler if iz.iz_id in hizlar]
        for i, p in enumerate(gorunen):
            for q in gorunen[i + 1:]:
                (hp, yp), (hq, yq) = hizlar[p.iz_id], hizlar[q.iz_id]
                if hp is None or hq is None or yp is None or yq is None:
                    continue
                if hp < a.min_hiz_boy or hq < a.min_hiz_boy:
                    continue
                if float(np.dot(yp, yq)) > np.cos(np.deg2rad(a.min_aci)):
                    continue
                if _ortusme(p.kutu, q.kutu) < a.min_ortusme:
                    continue
                if p.guven < a.min_guven or q.guven < a.min_guven:
                    continue
                if (self.kare_genisligi and min(p.boy_ref, q.boy_ref)
                        < a.min_boy_orani * self.kare_genisligi):
                    continue
                if max(p.boy_ref, q.boy_ref) > a.max_boy_orani * min(p.boy_ref, q.boy_ref):
                    continue
                kisa = min(p.kutu[3] - p.kutu[1], q.kutu[3] - q.kutu[1])
                if abs(p.kutu[3] - q.kutu[3]) > a.max_taban_farki * kisa:
                    continue
                if any(set(tm.izler) == {p.iz_id, q.iz_id} for tm in self._temaslar):
                    continue
                nokta = (np.array(p.merkez_ref) + np.array(q.merkez_ref)) / 2
                self._temaslar.append(_Temas(t, nokta, max(p.boy_ref, q.boy_ref), (p.iz_id, q.iz_id)))

        # 2) doğrulama: temas noktasının yanında duran araç
        yeni = []
        self._temaslar = [tm for tm in self._temaslar if t - tm.t <= a.dogrulama_s]
        for tm in list(self._temaslar):
            # Temas eden araçlardan biri yoluna devam edip uzaklaştıysa çarpışma değildir:
            # eğik/yatık bakışta önden geçen araç, kırmızıda durmakta olan aracın kutusuyla
            # çakışır (Chiang Mai'de yanlış alarm). Çarpışmada izler ya kaybolur ya orada kalır.
            gitti = False
            for i in tm.izler:
                g = self._gecmis.get(i)
                if g is not None and t - g.konumlar[-1][0] <= 0.5:
                    son = np.array(g.konumlar[-1][1:3])
                    gitti |= float(np.linalg.norm(son - tm.nokta)) > a.uzaklasma_boy * tm.boy
            if gitti:
                self._temaslar.remove(tm)
                continue
            if t - tm.t < a.durma_s:
                continue
            for iz in gorunen:
                g = self._gecmis[iz.iz_id]
                if iz.iz_id not in tm.izler and g.ilk_t < tm.t - a.yeni_iz_payi_s:
                    continue
                if np.linalg.norm(np.array(iz.merkez_ref) - tm.nokta) > a.yakinlik_boy * tm.boy:
                    continue
                if iz.guven < a.min_guven:
                    continue
                # Yeni iz, temastan önce aynı yerde duran bir aracın yeniden bulunmuş hâli olabilir
                # (önünden yaya/araç geçince iz kimliği değişir; Tjumen kavşağında yanlış alarm).
                if iz.iz_id not in tm.izler and self._onceden_orada(iz, tm.t - a.yeni_iz_payi_s):
                    continue
                # durma penceresi bütünüyle temastan sonra olmalı
                pencere = [k for k in g.konumlar if k[0] >= max(tm.t, t - a.durma_s)]
                if len(pencere) < 3 or pencere[-1][0] - pencere[0][0] < a.durma_s * 0.8:
                    continue
                # boy, duruş penceresinin ortancası: tek karede kutu başka araçla birleşip büyüyebilir
                oran = tm.boy / max(float(np.median([k[3] for k in pencere])), 1e-9)
                if not 1 / a.max_dogrulama_boy_orani <= oran <= a.max_dogrulama_boy_orani:
                    continue
                xy = np.array([(k[1], k[2]) for k in pencere])
                yayilma = float(np.linalg.norm(xy.max(0) - xy.min(0)))
                if yayilma / max(iz.boy_ref, 1e-9) / a.durma_s > a.durma_hiz_boy:
                    continue
                self._temaslar.remove(tm)
                if any(np.linalg.norm(tm.nokta - b) < 3 * tm.boy for b in self._bildirilen):
                    break   # aynı kaza ikinci kez bildirilmez
                self._bildirilen.append(tm.nokta)
                self.ihlalli_izler[iz.iz_id] = [TUR]
                yeni.append(Ihlal(TUR, "carpisma", iz.iz_id, iz.sinif, t, kare, iz.kutu))
                break

        eski = [i for i, g in self._gecmis.items() if t - g.konumlar[-1][0] > 10.0]
        for i in eski:
            del self._gecmis[i]
        return yeni
