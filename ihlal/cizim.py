"""Bölgelerin, araçların ve ihlal panelinin görüntü üzerine çizimi."""

from __future__ import annotations

import cv2
import numpy as np

from .bolgeler import Bolge
from .dengeleyici import donustur
from .kurallar import Iz
from .turler import ETIKETLER, RENKLER

LACIVERT = (110, 25, 10)   # normal araç kutusu (BGR)
INSAN_RENGI = (0, 110, 0)  # koyu yeşil: insan kutusu
KIRMIZI = (0, 0, 255)      # ihlal yapan araç
BEYAZ = (255, 255, 255)


def _k(img) -> float:
    """Çizim ölçeği: 4K/8K kare küçültülünce de kutu ve yazı görünsün (1280 genişlik = 1)."""
    return max(1.0, img.shape[1] / 1280)


def _ki(img, deger: float) -> int:
    return max(1, int(round(deger * _k(img))))


def _yazi(img, metin, konum, renk, olcek=0.8, kalinlik=2):
    x, y = int(konum[0]), int(konum[1])
    olcek, kalinlik = olcek * _k(img), _ki(img, kalinlik)
    cv2.putText(img, metin, (x, y), cv2.FONT_HERSHEY_SIMPLEX, olcek, (0, 0, 0), kalinlik + 3, cv2.LINE_AA)
    cv2.putText(img, metin, (x, y), cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalinlik, cv2.LINE_AA)


def bolgeleri_ciz(img, bolgeler: list[Bolge], M_ref_to_kare: np.ndarray, saydamlik=0.22):
    """Referans koordinatlarındaki bölgeleri mevcut kareye taşıyıp çizer."""
    katman = img.copy()
    cokgenler = []
    for b in bolgeler:
        pts = donustur(M_ref_to_kare, b.cokgen).astype(np.int32)
        cokgenler.append(pts)
        cv2.fillPoly(katman, [pts], RENKLER[b.tur])
    cv2.addWeighted(katman, saydamlik, img, 1 - saydamlik, 0, img)

    for b, pts in zip(bolgeler, cokgenler):
        renk = RENKLER[b.tur]
        cv2.polylines(img, [pts], True, renk, _ki(img, 2), cv2.LINE_AA)
        if b.yon_ok is not None:
            ok = donustur(M_ref_to_kare, b.yon_ok).astype(int)
            cv2.arrowedLine(img, tuple(ok[0]), tuple(ok[1]), renk, _ki(img, 4), cv2.LINE_AA, tipLength=0.15)
        merkez = pts.mean(axis=0)
        _yazi(img, ETIKETLER[b.tur], merkez, renk, 0.7, 2)


def akis_ciz(img, akis, M_ref_to_kare: np.ndarray, t: float, maks_ok: int = 400):
    """Öğrenilmiş akış yönlerini küçük oklarla çizer (yalnızca kararı kesin hücreler)."""
    if akis.hucre is None:
        return
    h, w = img.shape[:2]
    uzunluk = akis.hucre * 0.8
    for k, (merkez, yon) in enumerate(akis.guvenli_hucreler(t)):
        if k >= maks_ok:
            break
        p = donustur(M_ref_to_kare, [merkez - yon * uzunluk / 2, merkez + yon * uzunluk / 2])
        if not (0 <= p[1][0] < w and 0 <= p[1][1] < h):
            continue
        a, b = p.astype(int)
        cv2.arrowedLine(img, tuple(a), tuple(b), (255, 230, 120), _ki(img, 2), cv2.LINE_AA, tipLength=0.4)


SUREKLI_CIZGI_RENGI = (0, 220, 255)   # sarı: kırmızı ihlale ayrılmış


def serit_ciz(img, serit, M_ref_to_kare: np.ndarray):
    """Güvenilir sürekli çizgileri sarı çizer (referanstan taşıyarak)."""
    kalinlik = _ki(img, 2)
    for p1, p2 in serit.son_surekli_cizgiler_ref():
        a, b = donustur(M_ref_to_kare, [p1, p2]).astype(int)
        cv2.line(img, tuple(a), tuple(b), SUREKLI_CIZGI_RENGI, kalinlik, cv2.LINE_AA)


def _etiket_kutusu(img, satirlar: list[str], x: int, y_ust: int, zemin, olcek=0.55, kalinlik=1,
                   dolu: list | None = None, zorla: bool = True) -> bool:
    """Kutunun üstüne, dolu renkli zemin üzerinde beyaz yazı (asfaltta okunur).

    dolu: daha önce çizilmiş etiket dikdörtgenleri. Yeni etiket bunlardan biriyle
    çakışıyorsa ve zorla değilse çizilmez (uzakta sıralanmış araçlarda etiketler
    üst üste binip okunmaz oluyordu). Çizildiyse True döner."""
    yaz_tipi = cv2.FONT_HERSHEY_SIMPLEX
    olcek, kalinlik = olcek * _k(img), _ki(img, kalinlik)
    bosluk = _ki(img, 5)
    boyutlar = [cv2.getTextSize(s, yaz_tipi, olcek, kalinlik)[0] for s in satirlar]
    satir_h = max(h for _, h in boyutlar) + bosluk * 2
    gen = max(w for w, _ in boyutlar) + bosluk * 2
    yuk = satir_h * len(satirlar)
    h, w = img.shape[:2]
    y0 = y_ust - yuk if y_ust - yuk >= 0 else y_ust   # üstte yer yoksa kutunun içine
    x0 = min(max(0, x), max(0, w - gen))
    if dolu is not None:
        if not zorla and any(x0 < d[2] and d[0] < x0 + gen and y0 < d[3] and d[1] < y0 + yuk for d in dolu):
            return False
        dolu.append((x0, y0, x0 + gen, y0 + yuk))
    cv2.rectangle(img, (x0, y0), (x0 + gen, y0 + yuk), zemin, -1)
    for i, s in enumerate(satirlar):
        cv2.putText(img, s, (x0 + bosluk, y0 + satir_h * (i + 1) - bosluk), yaz_tipi, olcek, BEYAZ, kalinlik, cv2.LINE_AA)
    return True


def araclari_ciz(img, izler: list[Iz], ihlalli: dict[int, list[str]],
                 durumlar: dict[int, str] | None = None, renk=LACIVERT, dolu: list | None = None):
    """
    Kutu + etiket: '#ID sınıf güven' ve hareket durumu. Varsayılan renk
    lacivert (araç); insanlar için INSAN_RENGI verilir. İhlal yapan araç
    kırmızı çizilir, etikete ihlal türü eklenir.

    Etiketler çakışmasın diye önce ihlalli, sonra büyük (yakın) araçlar yazılır;
    yeri dolu olan etiket atlanır (kutu yine çizilir). Aynı karede birden çok çağrı
    aynı 'dolu' listesini paylaşabilir.
    """
    dolu = [] if dolu is None else dolu
    durumlar = durumlar or {}
    normal_renk = renk
    alan = lambda iz: (iz.kutu[2] - iz.kutu[0]) * (iz.kutu[3] - iz.kutu[1])   # noqa: E731
    for iz in sorted(izler, key=lambda iz: (iz.iz_id not in ihlalli, -alan(iz))):
        x1, y1, x2, y2 = (int(v) for v in iz.kutu)
        turler = ihlalli.get(iz.iz_id)
        renk = KIRMIZI if turler else normal_renk
        cv2.rectangle(img, (x1, y1), (x2, y2), renk, _ki(img, 3 if turler else 2))
        ust = f"#{iz.iz_id} {iz.sinif} {iz.guven:.2f}"
        durum = durumlar.get(iz.iz_id)
        satirlar = [f"{ust} | {durum}" if durum else ust]
        if turler:
            satirlar.append(", ".join(ETIKETLER[t] for t in dict.fromkeys(turler)))
        _etiket_kutusu(img, satirlar, x1, y1 - _ki(img, 2), renk, dolu=dolu, zorla=bool(turler))


def panel_ciz(img, kare: str, sayac: dict[str, int], kopma: bool = False):
    satirlar = [f"Kare: {kare}"] + [f"{ETIKETLER[t]}: {n}" for t, n in sayac.items()]
    if kopma:
        satirlar.append("UYARI: kamera hareketi kestirilemedi")
    k = _k(img)
    h = int((30 * len(satirlar) + 16) * k)
    alt = img[0:h, 0:int(430 * k)]
    alt[:] = cv2.convertScaleAbs(alt, alpha=0.4)
    for i, s in enumerate(satirlar):
        _yazi(img, s, (12 * k, (32 + 30 * i) * k), (255, 255, 255), 0.75, 2)


LAMBA_RENKLERI = {"kirmizi": (0, 0, 255), "sari": (0, 200, 255), "yesil": (0, 200, 0), None: (160, 160, 160)}


def isik_ciz(img, isik, denetim, M_ref_to_kare: np.ndarray):
    """Lambalar (okunan renkte kutu), genel durum ve trafikten öğrenilen durma çizgileri."""
    for (x1, y1, x2, y2), renk in isik.lambalar:
        cv2.rectangle(img, (x1, y1), (x2, y2), LAMBA_RENKLERI[renk], _ki(img, 3))
    durum_renk = LAMBA_RENKLERI.get(isik.durum, LAMBA_RENKLERI[None])
    for c in denetim.cizgiler:
        if len(c.duranlar) < denetim.ayarlar.min_duran:
            continue
        uclar = donustur(M_ref_to_kare, np.array(c.ciz_uclari()))
        cv2.line(img, tuple(int(v) for v in uclar[0]), tuple(int(v) for v in uclar[1]), durum_renk, _ki(img, 4))
    flasor = getattr(isik, "flasor", None)
    if flasor is not None and isik.gecmis and flasor(isik.gecmis[-1][0] if isik.durum != "kirmizi" else
                                                      (isik.kirmizi_basi or isik.gecmis[-1][0])):
        _yazi(img, "ISIK: FLASOR", (img.shape[1] - 330 * _k(img), 45 * _k(img)), LAMBA_RENKLERI[None], 1.1, 3)
        return
    _yazi(img, f"ISIK: {(isik.durum or '?').upper()}", (img.shape[1] - 330 * _k(img), 45 * _k(img)), durum_renk, 1.1, 3)


def kavga_ciz(img, kutular, etiket: str = "KAVGA"):
    """Son olayların (kavga, sınıflandırıcının bulduğu kaza) bölgesini kırmızı çerçeve ve etiketle çizer."""
    for x1, y1, x2, y2 in kutular:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), KIRMIZI, _ki(img, 4))
        _etiket_kutusu(img, [etiket], int(x1), int(y1), KIRMIZI, olcek=0.8, kalinlik=2)
