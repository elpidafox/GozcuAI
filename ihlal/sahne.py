"""
Sahne anlama: segmentasyon modeliyle yol alanlarını (yol, emniyet şeridi,
refüj, yaya geçidi) her videoda otomatik bulur.

Model eğitimi için bkz. egitim/ klasörü.

Segmentasyon her karede değil 'aralik' karede bir çalışır. Arada kalan
karelerde son maske, kamera dengeleyicinin dönüşümüyle mevcut kareye
taşınır: yer sabit olduğu için yerdeki alanlar da sabittir.
"""

from __future__ import annotations

import cv2
import numpy as np

from .dengeleyici import donustur
from .zebra import zebra_bul

# Sahne modellerinin sınıfları ve hangi ihlal kuralını beslediği.
# Model bu adlardan bazılarını bilmiyorsa o kural sessizce devre dışı kalır.
SAHNE_SINIFLARI = ("yol", "emniyet_seridi", "refuj", "yaya_gecidi")

# sahne sınıfı -> ihlal türü
SAHNE_KURALLARI = {
    "emniyet_seridi": "emniyet_seridi",   # hareket halinde emniyet şeridi kullanımı
    "yaya_gecidi": "yasak_park",          # yaya geçidinde durma/park
    # "refuj": "yasak_bolge" (refüje araç girmesi) KAPALI: eldeki refuj.pt uydu görüntülerinden
    # "araç girilemez alan" öğrendi; drone videosunda otopark, yan sokak ve kadraj kenarındaki
    # şeritleri de refüj sanıyor (17288122: trafik sınamasına rağmen 3 yanlış ihlal, 28.10).
    # Gerçek refüj verisiyle eğitilmiş model gelince açılacak; alan yine de çizilir.
}

# Çizim renkleri (BGR)
SAHNE_RENKLERI = {
    "yol": (200, 120, 40),   # asfaltta görünsün diye gri değil mavi
    "emniyet_seridi": (0, 215, 255),
    "refuj": (60, 160, 60),
    "yaya_gecidi": (255, 0, 255),   # beyaz çizgilerin üstünde beyaz görünmez: mor
}


def _buyut(cokgen: np.ndarray, kat: float) -> np.ndarray:
    """Çokgeni saran döndürülmüş dikdörtgen, merkezi sabit kenarları 'kat' katı."""
    if kat == 1:
        return cokgen
    (cx, cy), (w, h), aci = cv2.minAreaRect(np.asarray(cokgen, np.float32))
    return cv2.boxPoints(((cx, cy), (w * kat, h * kat), aci))


def cizgi_orani(gri: np.ndarray, cokgen: np.ndarray, esik: int = 25, hedef: int = 160) -> float:
    """
    Çokgenin içinde zeminden belirgin parlak (boya) piksellerin oranı (0-1).
    Zebra geçidinde çubuklar alanın kabaca üçte biri ile üçte ikisini kaplar. Ölçüm
    (11.11, model alanları): gerçek geçitler 0,27-0,67 (Chiang Mai, Tjumen); düz asfalt
    ve gökyüzü 0,00 (Montreal, Toronto); bina cephesi / bariyer 0,75-0,96 (E18, Karol Majek).
    """
    mk = np.zeros(gri.shape[:2], np.uint8)
    cv2.fillPoly(mk, [np.asarray(cokgen, np.int32)], 255)
    x, y, w, h = cv2.boundingRect(mk)
    if w < 4 or h < 4:
        return 0.0
    olc = min(1.0, hedef / min(w, h))
    kg = cv2.resize(gri[y:y + h, x:x + w], None, fx=olc, fy=olc, interpolation=cv2.INTER_AREA)
    km = cv2.resize(mk[y:y + h, x:x + w], (kg.shape[1], kg.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if not km.any():
        return 0.0
    k = max(5, int(min(kg.shape) * 0.35) | 1)
    tophat = cv2.morphologyEx(kg, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return float((tophat[km] > esik).mean())


class SahneModeli:

    def __init__(self, model_yolu: str, cihaz: str = "cuda", imgsz: int = 1024,
                 aralik: int = 5, conf: float = 0.3, olcek: int = 4, zebra_dogrula: bool = True,
                 gecit_conf: float = 0.15, gecit_genislet: float = 2.0, sabit: bool = False,
                 oy_orani: float = 0.5, oy_min_tur: int = 4, yol_min_ortusme: float = 0.15,
                 cizgi_araligi: tuple[float, float] = (0.10, 0.88), gecit_max_alan: float = 0.18):
        from .cikarim import model_yukle
        self.model = model_yukle(model_yolu)
        if getattr(self.model, "task", None) != "segment":
            raise ValueError(f"{model_yolu} bir segmentasyon modeli değil (task={self.model.task})")
        self.adlar = {int(k): str(v) for k, v in self.model.names.items()}
        self.cihaz, self.imgsz, self.aralik, self.conf = cihaz, imgsz, aralik, conf
        self.olcek = olcek          # etiket haritası 1/olcek çözünürlükte tutulur
        # Yaya geçidi alanı, içinde zebra deseni de bulunursa kabul edilir (bkz. zebra.py)
        self.zebra_dogrula = zebra_dogrula
        # Zebra doğrulaması yanlış alanları elediği için geçit modeli düşük güvenle çalışır ve
        # önerdiği alan büyütülerek aranır: drone'da model geçidin çoğu kez yarısını çiziyor
        # ya da düşük güvenle buluyor (28.10, 8 drone videosu: üç karede bulunan geçit 37 -> 67).
        if zebra_dogrula and "yaya_gecidi" in self.adlar.values():
            self.conf = min(self.conf, gecit_conf)
        self.gecit_genislet = gecit_genislet
        # Geçit hafızası (referans koordinatında): [çokgen, görülme sayısı]. Model bir turda
        # bulduğu geçidi sonraki turda kaçırabiliyor (araç üstünde, düşük güven); en az iki
        # turda doğrulanan geçit, kaçırıldığı turlarda da alan olarak kalır.
        self.gecit_min_gorulme = 2
        self._gecitler: list[list] = []
        # Sabit kamerada geçit alanı zamanla oylanır: kamera kıpırdamadığı için gerçek geçit
        # her turda aynı yerde çıkar; bir iki turda görünüp kaybolan alanlar (yanlış tespit,
        # geçen aracın üstü) geçit sayılmaz, araç üstünden geçerken kaçan gerçek geçit korunur.
        self.sabit = sabit
        # Sabit kamerada desen doğrulaması (zebra.py) perspektif yüzünden kullanılamaz; onun
        # yerine alandaki boya oranına bakılır (bkz. cizgi_orani): çizgisiz düz asfalt ve
        # neredeyse tümü parlak yüzeyler geçit sayılmaz.
        self.cizgi_araligi = cizgi_araligi
        # Tek bir geçit karenin bu oranından büyük olamaz. Ölçüm (11.11): gerçek geçitler
        # karenin %0,5-13'ü (Chiang Mai, Tjumen, Gaithersburg); Montreal'de düz betonun
        # geçit sanıldığı alan %20-29 (çizgi oranı 0,4-0,6, oranla ayrılmıyor).
        self.gecit_max_alan = gecit_max_alan
        self.oy_orani, self.oy_min_tur = oy_orani, oy_min_tur
        self._oy = None             # (h, w) float32: pikselin geçit çıktığı tur sayısı
        self._tur = 0
        # yol_maskesi(yukseklik, genislik, olcek) -> uint8 maske | None. Verilirse yol
        # (araçların geçtiği yer) ile örtüşmeyen geçit alanları atılır: bina cephesi, tabela.
        # Maske cömert olmalı (tek araç + pay): kısa videoda her şeritten araç geçmez.
        self.yol_maskesi = None
        self.yol_min_ortusme = yol_min_ortusme
        self._etiket = None         # (h, w) uint8, 255 = sınıf yok
        self._M = None              # maskenin üretildiği kare -> referans
        self._sayac = 0

    def guncelle(self, kare: np.ndarray, M: np.ndarray, zorla: bool = False):
        """Gerekirse segmentasyonu çalıştırır. M: bu kare -> referans dönüşümü."""
        if not zorla and self._etiket is not None and self._sayac % self.aralik:
            self._sayac += 1
            return
        self._sayac += 1
        if zorla:
            self._gecitler.clear()   # sahne değişti: eski referans koordinatları geçersiz
            self._oy = None
        h, w = kare.shape[:2]
        hs, ws = h // self.olcek, w // self.olcek
        etiket = np.full((hs, ws), 255, np.uint8)
        r = self.model.predict(kare, conf=self.conf, imgsz=self.imgsz, device=self.cihaz,
                               half=(self.cihaz == "cuda"), retina_masks=False, verbose=False)[0]
        gecit_sinifi = next((k for k, v in self.adlar.items() if v == "yaya_gecidi"), None)
        bu_tur = []
        gri = None
        if r.masks is not None and len(r.masks):
            # Düşük güvenliden yükseğe boya: çakışmada en güvenli sınıf kazanır
            sira = np.argsort(r.boxes.conf.cpu().numpy())
            siniflar = r.boxes.cls.cpu().numpy().astype(int)
            for k in sira:
                cokgenler = [r.masks.xy[k]]
                if len(cokgenler[0]) < 3:
                    continue
                if self.zebra_dogrula and self.adlar.get(int(siniflar[k])) == "yaya_gecidi":
                    # Modelin dağınık alanı yerine bulunan geçitlerin çubuklarını saran sınırlar
                    _, cokgenler = zebra_bul(kare, _buyut(cokgenler[0], self.gecit_genislet))
                    if cokgenler is None:
                        continue
                    bu_tur += cokgenler
                elif self.sabit and self.adlar.get(int(siniflar[k])) == "yaya_gecidi":
                    if gri is None:
                        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
                    alan = cv2.contourArea(np.asarray(cokgenler[0], np.float32)) / (h * w)
                    if alan > self.gecit_max_alan or not (
                            self.cizgi_araligi[0] <= cizgi_orani(gri, cokgenler[0]) <= self.cizgi_araligi[1]):
                        continue
                cv2.fillPoly(etiket, [(c / self.olcek).astype(np.int32) for c in cokgenler],
                             int(siniflar[k]))
        if self.zebra_dogrula and gecit_sinifi is not None:
            self._gecit_hafizasi(bu_tur, M, etiket, gecit_sinifi)
        if self.sabit and gecit_sinifi is not None:
            self._gecit_oyla(etiket, gecit_sinifi)
        self._etiket = etiket
        self._M = M.copy()

    def _gecit_oyla(self, etiket, sinif_no):
        """Sabit kamera: geçit alanını turlar arasında oylar, yol dışındaki alanları atar."""
        bu = etiket == sinif_no
        if self._oy is None or self._oy.shape != bu.shape:
            self._oy, self._tur = np.zeros(bu.shape, np.float32), 0
        self._oy += bu
        self._tur += 1
        kalici = self._oy >= self.oy_orani * self._tur if self._tur >= self.oy_min_tur else bu
        yol = self.yol_maskesi(*bu.shape, self.olcek) if self.yol_maskesi is not None else None
        if yol is not None and kalici.any():
            n, parca, istat, _ = cv2.connectedComponentsWithStats(kalici.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                x, y, gen, yuk, alan = istat[i]
                p = parca[y:y + yuk, x:x + gen] == i
                if np.count_nonzero(p & (yol[y:y + yuk, x:x + gen] > 0)) < self.yol_min_ortusme * alan:
                    kalici[y:y + yuk, x:x + gen][p] = False
        etiket[bu & ~kalici] = 255
        etiket[kalici & (etiket == 255)] = sinif_no

    def _gecit_hafizasi(self, bu_tur, M, etiket, sinif_no):
        """Bu turun geçitlerini hafızaya işler; doğrulanmış ama bu tur kaçan geçitleri boyar."""
        gorulen = set()
        for c in bu_tur:
            c_ref = donustur(M, c)
            m = c_ref.mean(0)
            for i, (eski, n) in enumerate(self._gecitler):
                e32 = eski.astype(np.float32)
                if (cv2.pointPolygonTest(e32, (float(m[0]), float(m[1])), False) >= 0
                        or cv2.pointPolygonTest(c_ref.astype(np.float32),
                                                tuple(map(float, eski.mean(0))), False) >= 0):
                    self._gecitler[i] = [c_ref, n + 1]   # en son bulunan sınır daha güncel
                    gorulen.add(i)
                    break
            else:
                self._gecitler.append([c_ref, 1])
                gorulen.add(len(self._gecitler) - 1)
        M_ters = np.linalg.inv(M)
        for i, (c_ref, n) in enumerate(self._gecitler):
            if i in gorulen or n < self.gecit_min_gorulme:
                continue
            c = donustur(M_ters, c_ref) / self.olcek
            cv2.fillPoly(etiket, [c.astype(np.int32)], int(sinif_no))

    def sinif(self, nokta_ref) -> str | None:
        """Referans koordinatındaki bir noktanın sahne sınıfı (yoksa None)."""
        if self._etiket is None:
            return None
        p = donustur(np.linalg.inv(self._M), [nokta_ref])[0] / self.olcek
        x, y = int(round(p[0])), int(round(p[1]))
        h, w = self._etiket.shape
        if not (0 <= x < w and 0 <= y < h):
            return None
        k = int(self._etiket[y, x])
        return None if k == 255 else self.adlar.get(k)

    def ciz(self, img: np.ndarray, M_kare: np.ndarray, saydamlik: float = 0.35):
        """Son maskeyi mevcut kareye taşıyıp yarı saydam boyar. M_kare: bu kare -> referans."""
        if self._etiket is None:
            return
        S = np.diag([self.olcek, self.olcek, 1.0])
        H = np.linalg.inv(M_kare) @ self._M @ S     # etiket pikseli -> mevcut kare pikseli
        h, w = img.shape[:2]
        # Tek kanallı etiket taşınır ve yalnızca boyanan dikdörtgen karıştırılır: 4K'da
        # üç kanallı maske + numpy indeksleme 114 ms/kare tutuyordu (profil, Karol Majek 4K).
        tasinan = cv2.warpPerspective(self._etiket, H, (w, h), flags=cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        for k, ad in self.adlar.items():
            if ad not in SAHNE_RENKLERI:
                continue
            maske = cv2.compare(tasinan, int(k), cv2.CMP_EQ)
            x, y, gen, yuk = cv2.boundingRect(maske)
            if gen == 0 or yuk == 0:
                continue
            bolge = img[y:y + yuk, x:x + gen]
            dolgu = np.empty_like(bolge)
            dolgu[:] = SAHNE_RENKLERI[ad]
            karisik = cv2.addWeighted(bolge, 1 - saydamlik, dolgu, saydamlik, 0)
            cv2.copyTo(karisik, maske[y:y + yuk, x:x + gen], bolge)


class CokluSahne:
    """
    Birden fazla sahne modelini birlikte kullanır (ör. ayrı veri setleriyle eğitilmiş
    yaya_gecidi.pt ve yol.pt). Bir noktanın sınıfı, listede ÖNCE gelen ve o noktada
    bir sınıf bulan modelden alınır; bu yüzden özel sınıflar (yaya geçidi) genel
    sınıflardan (yol) önce verilmelidir.
    """

    def __init__(self, modeller: list[SahneModeli]):
        if not modeller:
            raise ValueError("En az bir sahne modeli gerekli")
        self.modeller = modeller

    @property
    def adlar(self) -> dict[int, str]:
        tum = dict.fromkeys(ad for m in self.modeller for ad in m.adlar.values())
        return dict(enumerate(tum))

    def guncelle(self, kare, M, zorla: bool = False):
        for m in self.modeller:
            m.guncelle(kare, M, zorla)

    def sinif(self, nokta_ref):
        for m in self.modeller:
            s = m.sinif(nokta_ref)
            if s is not None:
                return s
        return None

    def ciz(self, img, M_kare, saydamlik: float = 0.35):
        for m in reversed(self.modeller):   # öncelikli model en üstte görünsün
            m.ciz(img, M_kare, saydamlik)
