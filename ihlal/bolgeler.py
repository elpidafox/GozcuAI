"""
İhlal bölgeleri.

Bölgeler referans karenin piksel koordinatlarında çokgen olarak tanımlanır
ve bir JSON dosyasında saklanır:

{
  "referans_kare": "1214.jpg",
  "bolgeler": [
    {"ad": "alt_yol", "tur": "ters_yon", "cokgen": [[x, y], ...],
     "yon_ok": [[x1, y1], [x2, y2]]},
    {"ad": "otopark", "tur": "yasak_park", "cokgen": [...], "sure_s": 5},
    {"ad": "emniyet", "tur": "emniyet_seridi", "cokgen": [...]},
    {"ad": "kapali_yol", "tur": "yasak_bolge", "cokgen": [...]}
  ]
}

yon_ok: izin verilen trafik yönünü gösteren ok (başlangıç -> bitiş).
sure_s: yasak_park için izin verilen en uzun durma süresi (saniye).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import numpy as np

BOLGE_TURLERI = ("ters_yon", "yasak_park", "emniyet_seridi", "yasak_bolge")


@dataclass
class Bolge:
    ad: str
    tur: str
    cokgen: np.ndarray                 # (N, 2) referans koordinatları
    yon_ok: np.ndarray | None = None   # (2, 2) yalnızca ters_yon
    sure_s: float | None = None        # yalnızca yasak_park

    def __post_init__(self):
        if self.tur not in BOLGE_TURLERI:
            raise ValueError(f"Bilinmeyen bölge türü: {self.tur} (geçerli: {BOLGE_TURLERI})")
        self.cokgen = np.asarray(self.cokgen, dtype=np.float32).reshape(-1, 2)
        if len(self.cokgen) < 3:
            raise ValueError(f"'{self.ad}' bölgesinin en az 3 köşesi olmalı")
        if self.tur == "ters_yon":
            if self.yon_ok is None:
                raise ValueError(f"'{self.ad}' ters_yon bölgesi için yon_ok gerekli")
            self.yon_ok = np.asarray(self.yon_ok, dtype=np.float64).reshape(2, 2)
            if np.linalg.norm(self.yon_ok[1] - self.yon_ok[0]) < 1e-6:
                raise ValueError(f"'{self.ad}' bölgesinin yon_ok uzunluğu sıfır")

    @property
    def yon(self) -> np.ndarray | None:
        """İzin verilen yönün birim vektörü."""
        if self.yon_ok is None:
            return None
        v = self.yon_ok[1] - self.yon_ok[0]
        return v / np.linalg.norm(v)

    def icinde_mi(self, nokta) -> bool:
        return cv2.pointPolygonTest(
            self.cokgen, (float(nokta[0]), float(nokta[1])), False
        ) >= 0

    def sozluk(self) -> dict:
        d = {"ad": self.ad, "tur": self.tur,
             "cokgen": [[round(float(x), 1), round(float(y), 1)] for x, y in self.cokgen]}
        if self.yon_ok is not None:
            d["yon_ok"] = [[round(float(x), 1), round(float(y), 1)] for x, y in self.yon_ok]
        if self.sure_s is not None:
            d["sure_s"] = self.sure_s
        return d


def bolgeleri_yukle(yol: str) -> tuple[str | None, list[Bolge]]:
    with open(yol, encoding="utf-8") as f:
        veri = json.load(f)
    bolgeler = [Bolge(**b) for b in veri.get("bolgeler", [])]
    adlar = [b.ad for b in bolgeler]
    if len(adlar) != len(set(adlar)):
        raise ValueError("Bölge adları benzersiz olmalı")
    return veri.get("referans_kare"), bolgeler


def bolgeleri_kaydet(yol: str, referans_kare: str | None, bolgeler: list[Bolge]):
    veri = {"referans_kare": referans_kare, "bolgeler": [b.sozluk() for b in bolgeler]}
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)
