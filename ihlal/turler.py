"""Olay türleri: ad, video üzerindeki etiket ve renk. Çizim, rapor ve arayüz hepsi buradan okur."""

from __future__ import annotations

from typing import NamedTuple


class Tur(NamedTuple):
    kisa: str       # arayüzdeki ad
    uzun: str       # rapordaki ad
    etiket: str     # video üzerindeki yazı (cv2.putText Türkçe karakter basamaz)
    renk: str       # arayüz ve rapor
    bgr: tuple      # video üzerindeki çizim


TURLER = {
    "kaza": Tur("Kaza", "Kaza (çarpışma)", "KAZA", "#d64545", (0, 0, 255)),
    "kavga": Tur("Kavga", "Kavga (insanlar arasında)", "KAVGA", "#a262c4", (0, 0, 255)),
    "kirmizi_isik": Tur("Kırmızı ışık", "Kırmızı ışık ihlali", "KIRMIZI ISIK", "#e07b2e", (0, 0, 200)),
    "serit_ihlali": Tur("Şerit ihlali", "Şerit ihlali", "SERIT IHLALI", "#bf9417", (60, 60, 255)),
    "ters_yon": Tur("Ters yön", "Ters yön", "TERS YON", "#2a9d8f", (230, 120, 0)),
    "yasak_park": Tur("Yasak park", "Yasak park / duraklama", "YASAK PARK", "#4a8cc9", (0, 140, 255)),
    "yaya_gecit_disi": Tur("Geçit dışı yaya", "Yaya geçidi dışından geçen yaya", "GECIT DISI YAYA", "#6f9e3f",
                           (0, 0, 255)),
    "emniyet_seridi": Tur("Emniyet şeridi", "Emniyet şeridi ihlali", "EMNIYET SERIDI", "#8a7f72", (0, 215, 255)),
    "yasak_bolge": Tur("Yasak bölge", "Yasak bölge", "YASAK BOLGE", "#7d8790", (200, 0, 200)),
}
OLAY_TURLERI = {"kaza", "kavga"}        # ihlal sayılmaz, ayrıca raporlanır
ETIKETLER = {t: x.etiket for t, x in TURLER.items()}
RENKLER = {t: x.bgr for t, x in TURLER.items()}


def uzun_ad(tur: str) -> str:
    return TURLER[tur].uzun if tur in TURLER else tur


def kisa_ad(tur: str) -> str:
    return TURLER[tur].kisa if tur in TURLER else tur
