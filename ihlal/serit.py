"""
Şerit çizgileri: sürekli çizgiyi geçerek şerit değiştirme ihlali için.

Etiketleme gerektirmeyen klasik görüntü işleme kullanılır; böylece her drone
videosunda doğrudan çalışır:

1. Top-hat dönüşümü: zeminden daha parlak, ince yapıları (yol çizgileri)
   öne çıkarır; geniş parlak alanları (beton, açık renkli çatı) bastırır.
   Sarı çizgiler için ayrıca renk eşiği uygulanır.
2. Araç kutuları maskelenir (beyaz araç tavanı çizgi sanılmasın).
3. Bağlı bileşenler: ince ve uzun olanlar çizgi adayıdır.
4. Sürekli / kesikli ayrımı UZUNLUKLA yapılır, birim araç boyudur
   (yükseklikten bağımsız): kesikli şerit parçaları ≈ 3-6 m ≈ ≤ 1,2 araç
   boyu; 2,5 araç boyundan uzun parça sürekli çizgi sayılır.

Çizgiler yerde sabit olduğu için referans koordinatlarında bir süre
hatırlanır: araç çizginin üzerine geldiğinde çizgiyi örtse bile birkaç kare
önce görülen çizgi kullanılır.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .dengeleyici import donustur, olcek as donusum_olcegi


@dataclass
class SeritAyarlari:
    tophat_boy_orani: float = 0.15    # top-hat çekirdeği = araç boyu x oran
    tophat_esik: int = 30             # parlaklık farkı (0-255)
    min_uzunluk_boy: float = 0.3      # bundan kısa parçalar gürültü
    maks_genislik_boy: float = 0.12   # bundan kalın parçalar çizgi değil
    min_incelik: float = 5.0          # uzunluk / genişlik
    surekli_boy: float = 2.5          # bundan uzun parça sürekli çizgi
    arac_pay_boy: float = 0.1         # araç kutusu maskesi bu kadar genişletilir
    aralik: int = 3                   # çizgi araması kaç karede bir
    hedef_boy_px: float = 60.0        # arama, araç bu kadar piksel olacak ölçekte yapılır
    hafiza_s: float = 5.0             # referans koordinatında hatırlama süresi
    # Şerit değişimi ~3-4 sn sürer, yanal hız ~0,2 araç boyu/sn: 1 sn'lik pencerede
    # aracın çizgiden uzaklaşması eşiği geçmez; 3 sn yeterli yanal yer değiştirme verir.
    gecis_penceresi_s: float = 3.0    # araç yolu bu süre öncesinden bugüne kontrol edilir
    gecis_min_uzaklik_boy: float = 0.15   # iki uç da çizgiden en az bu kadar uzakta olmalı
    # Şerit değişimi çizgiye neredeyse paralel bir harekettir (50 km/sa'te ~5°). Çizgiyi
    # dik geçen araç (durma çizgisi, yaya geçidi, kavşakta dönüş) şerit değiştirmiyordur.
    gecis_maks_aci: float = 30.0      # derece; hareket ile çizgi arasındaki en büyük açı
    # Tek aramada görülen çizgi (far yansıması, gölge, tek karelik gürültü) güvenilmez:
    # aynı yerde en az bu kadar aramada görülen çizgi kullanılır ve çizilir.
    min_gorulme: int = 2
    eslesme_boy: float = 0.3          # iki aramadaki çizgi bu kadar yakınsa aynı çizgidir
    # Araçlar bundan küçükse (düşük çözünürlük, yüksek/eğik çekim) kesikli çizginin
    # boşlukları seçilemez, kesikli çizgi sürekli sanılır: kural devre dışı kalır.
    min_arac_px: float = 32.0
    # Sabit kamerada çizgi yalnızca yolun (araçların geçtiği yerin) üstünde aranır: gökyüzündeki
    # direk, köprü kenarı, tabela ayağı ince ve parlak olduğu için sürekli çizgi sanılıyordu
    # (Jane Byrne: gökyüzünde iki sarı çizgi). Çizgi üzerindeki örnek noktaların en az bu
    # oranı yol maskesinde olmalı.
    yol_min_oran: float = 0.6


@dataclass
class Cizgi:
    p1: np.ndarray        # (2,) uç noktası
    p2: np.ndarray
    uzunluk: float        # px (bulunduğu koordinat sisteminde)
    genislik: float
    surekli: bool


def cizgileri_bul(kare: np.ndarray, boy_px: float, arac_kutulari=None,
                  ayarlar: SeritAyarlari | None = None) -> list[Cizgi]:
    """Karedeki yol çizgisi parçalarını bulur (kare piksel koordinatlarında)."""
    a = ayarlar or SeritAyarlari()
    # Hız için küçültme: araç ~60 px olacak şekilde (çizgiler hâlâ 2-3 px kalır).
    # Ölçüm (FullHD, araç ~104 px): 135 ms -> küçültme + ön eleme ile çok daha az.
    olcek = min(1.0, a.hedef_boy_px / max(boy_px, 1.0))
    if olcek < 1.0:
        kare = cv2.resize(kare, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        if arac_kutulari is not None and len(arac_kutulari):
            arac_kutulari = np.asarray(arac_kutulari, dtype=np.float64) * olcek
    tam_boy_px, boy_px = boy_px, boy_px * olcek

    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    k = max(5, int(round(a.tophat_boy_orani * boy_px)) | 1)
    tophat = cv2.morphologyEx(gri, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    maske = (tophat > a.tophat_esik).astype(np.uint8)

    # Sarı çizgi (yol çalışması, bazı kenar çizgileri)
    hsv = cv2.cvtColor(kare, cv2.COLOR_BGR2HSV)
    sari = cv2.inRange(hsv, (15, 90, 120), (35, 255, 255))
    maske |= (cv2.morphologyEx(sari, cv2.MORPH_TOPHAT,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))) > 0).astype(np.uint8)

    if arac_kutulari is not None and len(arac_kutulari):
        pay = a.arac_pay_boy * boy_px
        h, w = maske.shape
        for x1, y1, x2, y2 in np.asarray(arac_kutulari):
            maske[max(0, int(y1 - pay)):min(h, int(y2 + pay)),
                  max(0, int(x1 - pay)):min(w, int(x2 + pay))] = 0

    n, etiket, istat, _ = cv2.connectedComponentsWithStats(maske, connectivity=8)
    min_alan = max(6, int(a.min_uzunluk_boy * boy_px))
    maks_gen = a.maks_genislik_boy * boy_px
    cizgiler = []
    for i in range(1, n):
        alan = istat[i, cv2.CC_STAT_AREA]
        if alan < min_alan:
            continue
        bw, bh = istat[i, cv2.CC_STAT_WIDTH], istat[i, cv2.CC_STAT_HEIGHT]
        if max(bw, bh) < a.min_uzunluk_boy * boy_px:
            continue
        # Ucuz ön eleme: ince bir çizginin alanı ≈ uzunluk x genişlik ≤ köşegen x maks genişlik.
        # Geniş parlak lekeler (beton, çatı) piksel koordinatı çıkarılmadan elenir.
        if alan > np.hypot(bw, bh) * maks_gen * 1.5:
            continue
        x0, y0 = istat[i, cv2.CC_STAT_LEFT], istat[i, cv2.CC_STAT_TOP]
        pts = cv2.findNonZero((etiket[y0:y0 + bh, x0:x0 + bw] == i).astype(np.uint8))
        if pts is None:
            continue
        pts = pts.reshape(-1, 2)
        if len(pts) > 300:
            pts = pts[np.linspace(0, len(pts) - 1, 300).astype(int)]
        pts = (pts + [x0, y0]).astype(np.float32)
        (cx, cy), (rw, rh), aci = cv2.minAreaRect(pts)
        uzunluk, genislik = max(rw, rh), max(min(rw, rh), 1.0)
        if (uzunluk < a.min_uzunluk_boy * boy_px or genislik > a.maks_genislik_boy * boy_px
                or uzunluk / genislik < a.min_incelik):
            continue
        # Uzun kenar yönü
        rad = np.deg2rad(aci if rw >= rh else aci + 90)
        d = np.array([np.cos(rad), np.sin(rad)]) * uzunluk / 2
        c = np.array([cx, cy])
        cizgiler.append(Cizgi(c - d, c + d, float(uzunluk), float(genislik), False))

    cizgiler = _ortulenleri_birlestir(cizgiler, arac_kutulari, boy_px, a)
    for c in cizgiler:
        c.surekli = c.uzunluk >= a.surekli_boy * boy_px
        if olcek < 1.0:   # tam çözünürlük koordinatlarına dön
            c.p1, c.p2 = c.p1 / olcek, c.p2 / olcek
            c.uzunluk, c.genislik = c.uzunluk / olcek, c.genislik / olcek
    return cizgiler


def _ortulenleri_birlestir(cizgiler: list[Cizgi], kutular, boy_px: float,
                           a: SeritAyarlari) -> list[Cizgi]:
    """
    Üzerinde araç olan sürekli çizgi, araç maskelendiği için parçalara bölünür ve
    parçalar kısa (kesikli) görünür. Aynı doğru üzerindeki iki parçanın arasındaki
    boşluk bir araç kutusuyla açıklanıyorsa parçalar birleştirilir. Kesikli
    şeritlerin boşlukları araçla açıklanmadığı sürece birleşmez.
    """
    if kutular is None or len(kutular) == 0 or len(cizgiler) < 2:
        return cizgiler
    pay = (a.arac_pay_boy + 0.1) * boy_px
    k = np.asarray(kutular, dtype=np.float64)[:, :4] + [-pay, -pay, pay, pay]
    cizgiler = list(cizgiler)
    uc = np.array([(c.p1, c.p2) for c in cizgiler], dtype=np.float64)        # (n, 2 uç, 2)
    yon = (uc[:, 1] - uc[:, 0]) / np.maximum([c.uzunluk for c in cizgiler], 1e-9)[:, None]

    def kutularda(p):      # (..., 2) -> (..., kutu sayısı)
        x, y = p[..., 0, None], p[..., 1, None]
        return (k[:, 0] <= x) & (x <= k[:, 2]) & (k[:, 1] <= y) & (y <= k[:, 3])

    icinde = kutularda(uc)
    paralel = np.cos(np.deg2rad(6))

    def birlesir(i, j):
        """i < j çiftleri birleşir mi: paralel, aynı doğru üzerinde ve aradaki boşluğun iki ucu aynı araç kutusunda."""
        tamam = np.zeros(len(i), bool)
        s = np.flatnonzero(np.abs((yon[i] * yon[j]).sum(1)) >= paralel)
        a1, ab, orta = uc[i[s], 0], uc[i[s], 1] - uc[i[s], 0], uc[j[s]].mean(1)
        n = np.maximum(np.linalg.norm(ab, axis=1), 1e-9)
        uzak = np.abs(ab[:, 0] * (orta[:, 1] - a1[:, 1]) - ab[:, 1] * (orta[:, 0] - a1[:, 0])) / n
        s = s[uzak <= 0.06 * boy_px]
        en_yakin = np.linalg.norm(uc[i[s]][:, :, None] - uc[j[s]][:, None], axis=3).reshape(-1, 4).argmin(1)
        tamam[s] = (icinde[i[s], en_yakin // 2] & icinde[j[s], en_yakin % 2]).any(1)
        return tamam

    # Çiftler bir kez toplu denetlenir; birleşmeden sonra yalnızca değişen çizginin çiftleri yenilenir. (Her
    # birleşmede baştan taranan eski döngü, kalabalık drone görüntüsünde analiz süresinin üçte ikisini alıyordu.)
    n = len(cizgiler)
    cift = np.zeros((n, n), bool)
    i, j = np.triu_indices(n, 1)
    cift[i, j] = birlesir(i, j)
    kalan = np.ones(n, bool)
    while cift.any():
        i, j = divmod(int(cift.argmax()), n)
        # Birleşik parça: i'nin doğrultusunda en uç iki nokta
        tum = np.concatenate([uc[i], uc[j]])
        izd = tum @ yon[i]
        p1, p2 = tum[izd.argmin()], tum[izd.argmax()]
        c = cizgiler[i] = Cizgi(p1, p2, float(np.linalg.norm(p2 - p1)),
                                max(cizgiler[i].genislik, cizgiler[j].genislik), False)
        uc[i], yon[i] = (p1, p2), (p2 - p1) / max(c.uzunluk, 1e-9)
        icinde[i] = kutularda(uc[i])
        kalan[j] = False
        cift[j], cift[:, j] = False, False
        once, sonra = np.flatnonzero(kalan[:i]), i + 1 + np.flatnonzero(kalan[i + 1:])
        cift[once, i] = birlesir(once, np.full(len(once), i))
        cift[i, sonra] = birlesir(np.full(len(sonra), i), sonra)
    return [c for c, x in zip(cizgiler, kalan) if x]


def _nokta_dogru_uzaklik(p, a, b) -> float:
    ab = b - a
    n = np.linalg.norm(ab)
    if n < 1e-9:
        return float(np.linalg.norm(p - a))
    return float(abs(ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])) / n)


def _kesisir(p, q, a, b) -> bool:
    """[p,q] ve [a,b] doğru parçaları kesişiyor mu (uç dokunmaları hariç)."""
    def capraz(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    d1, d2 = capraz(a, b, p), capraz(a, b, q)
    d3, d4 = capraz(p, q, a), capraz(p, q, b)
    return d1 * d2 < 0 and d3 * d4 < 0


@dataclass
class _HafizaCizgisi:
    t: float              # son görülme zamanı
    p1: np.ndarray        # referans koordinatında uçlar (son görülen hali)
    p2: np.ndarray
    gorulme: int = 1      # kaç ayrı aramada görüldü


class SeritIzleyici:
    """
    Sürekli çizgileri referans koordinatlarında hatırlar ve geçişleri sorgular.
    Aynı çizgi her aramada yeniden bulunur; yakın ve paralel olanlar tek kayıtta
    birleştirilir, böylece hafızada kopyalar birikmez ve titreyen tek seferlik
    tespitler (gürültü) güvenilir çizgilerden ayrılır.
    """

    def __init__(self, ayarlar: SeritAyarlari | None = None):
        self.ayarlar = ayarlar or SeritAyarlari()
        self._hafiza: list[_HafizaCizgisi] = []
        self._sayac = 0
        self.son_cizgiler: list[Cizgi] = []   # son aramada bulunanlar (kare koordinatında)
        # yol_maskesi(yukseklik, genislik) -> uint8 maske | None (kare çözünürlüğünde olması
        # gerekmez). Verilirse yol dışındaki çizgiler atılır; maske henüz yoksa (yeterince
        # araç görülmedi) hiçbir çizgi kabul edilmez.
        self.yol_maskesi = None

    def _yolda(self, c: Cizgi, maske, kare_boyutu) -> bool:
        h, w = kare_boyutu
        mh, mw = maske.shape[:2]
        n = var = 0
        for k in np.linspace(0.0, 1.0, 9):
            x, y = c.p1 + (c.p2 - c.p1) * k
            i, j = int(x * mw / w), int(y * mh / h)
            n += 1
            var += 0 <= i < mw and 0 <= j < mh and maske[j, i] > 0
        return var >= self.ayarlar.yol_min_oran * n

    def sifirla(self):
        self._hafiza.clear()
        self.son_cizgiler = []

    def guncelle(self, kare, M: np.ndarray, t: float, boy_px: float, arac_kutulari=None,
                 zorla: bool = False):
        a = self.ayarlar
        self._sayac += 1
        self._hafiza = [h for h in self._hafiza if t - h.t <= a.hafiza_s]
        if not zorla and (self._sayac - 1) % a.aralik:
            return
        self.yetersiz_cozunurluk = boy_px < a.min_arac_px
        self.son_cizgiler = cizgileri_bul(kare, boy_px, arac_kutulari, a)
        if self.yol_maskesi is not None:
            h, w = kare.shape[:2]
            maske = self.yol_maskesi(max(1, h // 4), max(1, w // 4))
            self.son_cizgiler = ([] if maske is None else
                                 [c for c in self.son_cizgiler if self._yolda(c, maske, (h, w))])
        self._sahne_boy_ref = boy_px * donusum_olcegi(M)
        tolerans = a.eslesme_boy * self._sahne_boy_ref
        for c in self.son_cizgiler:
            if c.surekli:
                p1, p2 = donustur(M, [c.p1, c.p2])
                self._ekle(t, p1, p2, tolerans)

    def _ekle(self, t, p1, p2, tolerans):
        u = (p2 - p1) / max(np.linalg.norm(p2 - p1), 1e-9)
        orta = (p1 + p2) / 2
        for h in self._hafiza:
            if h.t == t:   # aynı aramada bulunan başka çizgiyle birleştirme
                continue
            hu = (h.p2 - h.p1) / max(np.linalg.norm(h.p2 - h.p1), 1e-9)
            if (abs(float(u @ hu)) >= np.cos(np.deg2rad(8))
                    and _nokta_dogru_uzaklik(orta, h.p1, h.p2) <= tolerans
                    and _nokta_dogru_uzaklik((h.p1 + h.p2) / 2, p1, p2) <= tolerans):
                if float(u @ hu) < 0:   # uçları aynı sıraya getir
                    p1, p2 = p2, p1
                # Uçlar her aramada biraz farklı bulunur (araç örtmesi, gürültü):
                # ortalama alınır, çizim karede zıplamaz.
                h.p1, h.p2 = (h.p1 + p1) / 2, (h.p2 + p2) / 2
                h.t, h.gorulme = t, h.gorulme + 1
                return
        self._hafiza.append(_HafizaCizgisi(t, p1, p2))

    def surekli_cizgiler_ref(self):
        """Güvenilir (en az min_gorulme aramada görülmüş) sürekli çizgiler."""
        return [(h.p1, h.p2) for h in self._hafiza if h.gorulme >= self.ayarlar.min_gorulme]

    def son_surekli_cizgiler_ref(self):
        """Çizim için: güvenilir çizgilerin son görülen halleri (tekrar yok)."""
        return self.surekli_cizgiler_ref()

    def gecis(self, p_eski, p_yeni, boy_ref: float, yol=None) -> bool:
        """
        Araç p_eski -> p_yeni yolunda bir sürekli çizgiyi şerit değiştirerek geçti mi?
        yol: aracın bu aralıkta izlediği gerçek noktalar. Verilirse çizgiyi yalnızca iki uç
        arasındaki düz kiriş değil, gerçek yol da kesmelidir: dönen aracın kirişi, yanından
        geçtiği kenar çizgisini keser (Kompozitorov kavşağında 16 yanlış ihlal).
        """
        if getattr(self, "yetersiz_cozunurluk", False):
            return False
        p_eski, p_yeni = np.asarray(p_eski, float), np.asarray(p_yeni, float)
        # Motosiklet gibi küçük araçta kutu titremesi kendi boyuna göre büyüktür:
        # pay, sahnedeki tipik araç boyundan küçük alınmaz.
        min_d = self.ayarlar.gecis_min_uzaklik_boy * max(boy_ref, getattr(self, "_sahne_boy_ref", 0.0))
        v = p_yeni - p_eski
        v_boy = np.linalg.norm(v)
        if v_boy < 1e-9:
            return False
        maks_cos = np.cos(np.deg2rad(self.ayarlar.gecis_maks_aci))
        for a, b in self.surekli_cizgiler_ref():
            u = b - a
            paralel = abs(float(v @ u)) / (v_boy * max(np.linalg.norm(u), 1e-9)) >= maks_cos
            if (paralel and _kesisir(p_eski, p_yeni, a, b)
                    and _nokta_dogru_uzaklik(p_eski, a, b) >= min_d
                    and _nokta_dogru_uzaklik(p_yeni, a, b) >= min_d):
                if yol is None or len(yol) < 3:
                    return True
                # tam çizginin üstüne düşen noktalar atlanır (uç dokunması kesişme sayılmıyor)
                u = b - a
                nokta = [q for q in (np.asarray(q, float) for q in yol)
                         if abs(u[0] * (q[1] - a[1]) - u[1] * (q[0] - a[0])) > 1e-9]
                if any(_kesisir(q1, q2, a, b) for q1, q2 in zip(nokta, nokta[1:])):
                    return True
        return False
