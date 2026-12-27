"""
Yaya geçidi (zebra) doğrulaması: etiketsiz görüntü işleme.

Segmentasyon modeli yerden çekilmiş görüntülerle eğitildi; drone görüntüsünde
bina cephesi, park etmiş araç sırası, ağaçlık gibi alanları da "yaya geçidi"
sanabiliyor. Bir yaya geçidi ise yukarıdan bakınca çok belirgindir: aynı yöne
bakan, eşit aralıklı, kalın beyaz çubuklar. Model bir alan önerdiğinde o alanın
içinde bu desen aranır; ikisi de "geçit" derse alan geçit sayılır.

Ölçekten bağımsızdır: çubuk boyu ≈ geçidin eni (önerilen alanın kısa kenarı)
alınır, eşikler buna göre ayarlanır; drone yüksekliği bilinmese de çalışır.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ZebraAyarlari:
    tophat_esik: int = 25          # zeminden parlaklık farkı (0-255)
    min_cubuk: int = 4             # en az bu kadar paralel çubuk
    min_incelik: float = 2.0       # çubuk uzunluğu / genişliği
    min_dolgunluk: float = 0.55    # çubuk alanı / döndürülmüş kutu alanı (dikdörtgen mi)
    aci_tolerans: float = 12.0     # derece; çubuklar birbirine paralel
    boy_tolerans: float = 0.5      # çubuk uzunlukları medyandan en çok bu oranda sapar
    aralik_tolerans: float = 0.3   # aralık, temel aralığın tam katından en çok bu kadar sapar
    min_duzenli_oran: float = 0.7  # aralıkların en az bu oranı düzenli olmalı
    min_boy_aralik: float = 2.2    # çubuk boyu / çubuk aralığı: zebrada ~3-4, yan yana park
                                   # etmiş araç sırasında ~2 (araç boyu 4,5 m, aralık ~2,4 m)
    min_en_aralik: float = 0.3     # çubuk eni / çubuk aralığı: zebrada 0,4-0,9 (çubuk ≈ boşluk),
                                   # park yeri çizgilerinde ~0,15 (ince çizgi, geniş aralık)
    hedef_en: int = 120            # inceleme, geçit eni bu kadar piksel olacak ölçekte yapılır


def _cubuklar(gri: np.ndarray, kisa_kenar: float, a: ZebraAyarlari):
    """Kırpıntıdaki parlak, dikdörtgen, uzun parçalar: (merkez, birim yön, uzunluk, genişlik)."""
    # Çubuk eni ≈ geçit eninin 1/10-1/5'i; top-hat çekirdeği çubuk eninden geniş olmalı
    k = max(5, int(kisa_kenar * 0.35) | 1)
    tophat = cv2.morphologyEx(gri, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    # Gece aydınlatması asfaltı da parlatır; sabit eşikte çubuklar zemin üzerinden
    # birbirine bağlanır. Eşik, alandaki en parlak yapılara (çubuklara) göre yükseltilir.
    dolu = tophat[gri > 0]
    esik = max(a.tophat_esik, 0.45 * float(np.percentile(dolu, 95))) if dolu.size else a.tophat_esik
    maske = (tophat > esik).astype(np.uint8)
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, etiket, istat, _ = cv2.connectedComponentsWithStats(maske, connectivity=8)
    min_uzunluk = 0.25 * kisa_kenar
    sonuc = []
    for i in range(1, n):
        alan = istat[i, cv2.CC_STAT_AREA]
        if alan < 12:
            continue
        x0, y0 = istat[i, cv2.CC_STAT_LEFT], istat[i, cv2.CC_STAT_TOP]
        bw, bh = istat[i, cv2.CC_STAT_WIDTH], istat[i, cv2.CC_STAT_HEIGHT]
        if max(bw, bh) < min_uzunluk:
            continue
        pts = cv2.findNonZero((etiket[y0:y0 + bh, x0:x0 + bw] == i).astype(np.uint8))
        (cx, cy), (rw, rh), aci = cv2.minAreaRect(pts.reshape(-1, 2).astype(np.float32))
        uzunluk, genislik = max(rw, rh), max(min(rw, rh), 1.0)
        if (uzunluk < min_uzunluk or uzunluk / genislik < a.min_incelik
                or alan / (uzunluk * genislik) < a.min_dolgunluk):
            continue
        rad = np.deg2rad(aci if rw >= rh else aci + 90)
        sonuc.append((np.array([cx + x0, cy + y0]), np.array([np.cos(rad), np.sin(rad)]),
                      float(uzunluk), float(genislik)))
    return sonuc


def _desen(cubuklar, a: ZebraAyarlari):
    """Çubuklardan yaya geçidi dizilimi: ("zebra", grup) ya da (red nedeni, None)."""
    if len(cubuklar) < a.min_cubuk:
        return f"az_cubuk {len(cubuklar)}", None

    # En kalabalık paralel grup (yön farkı 180° periyodik)
    acilar = np.array([np.degrees(np.arctan2(u[1], u[0])) % 180 for _, u, _, _ in cubuklar])
    en_iyi = []
    for ac in acilar:
        fark = np.abs((acilar - ac + 90) % 180 - 90)
        grup = np.where(fark <= a.aci_tolerans)[0]
        if len(grup) > len(en_iyi):
            en_iyi = grup
    if len(en_iyi) < a.min_cubuk:
        return f"paralel_az {len(en_iyi)}", None
    grup = [cubuklar[i] for i in en_iyi]

    # Benzer uzunluk
    med = np.median([c[2] for c in grup])
    grup = [c for c in grup if abs(c[2] - med) <= a.boy_tolerans * med]
    if len(grup) < a.min_cubuk:
        return f"benzer_boy_az {len(grup)}", None

    # Çubuklar yan yana dizilir: merkezler çubuk yönüne DİK eksende sıralanır ve
    # aralıklar düzenlidir; çubuk yönündeki kayma çubuk boyuna göre küçüktür.
    u = np.mean([c[1] * np.sign(c[1] @ grup[0][1]) for c in grup], axis=0)
    u /= np.linalg.norm(u)
    dik = np.array([-u[1], u[0]])
    merkezler = np.array([c[0] for c in grup])
    boyuna = merkezler @ u
    # Alanın içinde geçide paralel başka çizgiler (şerit çizgisi) ya da L biçimli iki
    # geçit olabilir: çubuk yönünde aynı hizada duranlar (en kalabalık hiza) alınır.
    hizali = np.abs(boyuna - np.median(boyuna)) <= 0.4 * med
    if hizali.sum() < a.min_cubuk:
        return f"dizilim_kayik {int(hizali.sum())}", None
    grup = [c for c, h in zip(grup, hizali) if h]
    enine = np.sort(merkezler[hizali] @ dik)
    araliklar = np.diff(enine)
    araliklar = araliklar[araliklar > 0.25 * np.median([c[3] for c in grup])]   # aynı çubuğun parçaları
    if len(araliklar) < a.min_cubuk - 1:
        return f"aralik_az {len(araliklar)}", None
    # Üstünde araç olan çubuklar görünmez: boşluk normal aralığın katı olur.
    # Aralıkların çoğu temel aralığın bir tam katına yakınsa dizilim düzenlidir.
    temel = np.percentile(araliklar, 25)
    kat = araliklar / temel
    oran = float((np.abs(kat - np.round(kat)) <= a.aralik_tolerans).mean())
    if oran < a.min_duzenli_oran:
        return f"aralik_duzensiz {oran:.2f}", None
    boy_aralik = float(np.median([c[2] for c in grup])) / temel
    if boy_aralik < a.min_boy_aralik:
        return f"kisa_cubuk {boy_aralik:.2f}", None
    en_aralik = float(np.median([c[3] for c in grup])) / temel
    if en_aralik < a.min_en_aralik:
        return f"ince_cizgi {en_aralik:.2f}", None
    return "zebra", grup


def zebra_bul(kare: np.ndarray, cokgen: np.ndarray, ayarlar: ZebraAyarlari | None = None):
    """
    Çokgen (N, 2 piksel) alanında yaya geçidi deseni arar.
    Döndürür: (sonuç, geçit çokgenleri) — sonuç "zebra" ise her çokgen, bulunan bir
    geçidin çubuklarını saran gerçek sınırdır (karenin piksel koordinatında); değilse
    (red nedeni, None).

    Model önerdiği alanı kimi zaman çok geniş çizer (yol, bina da içinde). Geçidin eni
    alanın kısa kenarına eşit varsayılırsa görüntü fazla küçültülür ve çubuklar kaybolur;
    bu yüzden en, kısa kenarın 1, 1/2, 1/3, 1/4 ve 1/6'sı denenerek aranır.
    """
    a = ayarlar or ZebraAyarlari()
    cokgen = np.asarray(cokgen, np.float32).reshape(-1, 2)
    if len(cokgen) < 3:
        return "gecersiz_cokgen", None
    (_, _), (rw, rh), _ = cv2.minAreaRect(cokgen)
    kisa = min(rw, rh)
    if kisa < 8:
        return "cok_kucuk", None

    h, w = kare.shape[:2]
    x1, y1 = np.floor(cokgen.min(0) - 0.1 * kisa).astype(int)
    x2, y2 = np.ceil(cokgen.max(0) + 0.1 * kisa).astype(int)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return "cok_kucuk", None
    kirp_tam = kare[y1:y2, x1:x2]
    ilk_sebep = None
    bulunan = []   # (çokgen, merkez) — farklı ölçeklerde aynı geçit tekrar sayılmasın
    for bolen in (1, 2, 3, 4, 6):
        en = kisa / bolen
        if en < 10:
            break
        olcek = min(1.0, a.hedef_en / en)
        kirp = (cv2.resize(kirp_tam, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
                if olcek < 1.0 else kirp_tam)
        gri = cv2.cvtColor(kirp, cv2.COLOR_BGR2GRAY) if kirp.ndim == 3 else kirp
        # Yalnızca önerilen alanın içi (dışarıdaki şerit çizgileri, araçlar sayılmasın)
        alan_maske = np.zeros(gri.shape, np.uint8)
        cv2.fillPoly(alan_maske, [((cokgen - [x1, y1]) * olcek).astype(np.int32)], 1)
        gri = gri * cv2.dilate(alan_maske, np.ones((5, 5), np.uint8))
        cubuklar = _cubuklar(gri, en * olcek, a)
        # Model tek alana birden çok geçit sığdırabilir (kavşağın iki kolu):
        # bulunan geçidin çubukları çıkarılıp kalanlarda yeniden aranır.
        while True:
            sebep, grup = _desen(cubuklar, a)
            ilk_sebep = ilk_sebep or sebep
            if grup is None:
                break
            koseler = []
            for m, u, uz, gen in grup:
                dik = np.array([-u[1], u[0]])
                for su in (-0.5, 0.5):
                    for sd in (-0.5, 0.5):
                        koseler.append(m + u * uz * su + dik * gen * sd)
            kabuk = cv2.convexHull(np.array(koseler, np.float32)).reshape(-1, 2) / olcek + [x1, y1]
            merkez = kabuk.mean(0)
            if not any(cv2.pointPolygonTest(k.astype(np.float32), tuple(map(float, merkez)), False) >= 0
                       for k in bulunan):
                bulunan.append(kabuk)
            kullanilan = {id(c) for c in grup}
            cubuklar = [c for c in cubuklar if id(c) not in kullanilan]
    if bulunan:
        return "zebra", bulunan
    return ilk_sebep, None


def zebra_incele(kare: np.ndarray, cokgen: np.ndarray, ayarlar: ZebraAyarlari | None = None) -> str:
    """"zebra" ya da reddin nedeni (ayar yaparken hangi kontrolün takıldığını görmek için)."""
    return zebra_bul(kare, cokgen, ayarlar)[0]


def zebra_mi(kare: np.ndarray, cokgen: np.ndarray, ayarlar: ZebraAyarlari | None = None) -> bool:
    """Karedeki çokgen alanında yaya geçidi deseni var mı?"""
    return zebra_incele(kare, cokgen, ayarlar) == "zebra"

