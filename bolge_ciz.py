"""
Bölge çizim aracı: referans kare üzerinde ihlal bölgelerini fareyle tanımlar.

Kullanım:
    python bolge_ciz.py --kare veri/kareler/1214.jpg --cikti bolgeler/otoyol.json

Tuşlar:
    1  ters yön bölgesi      2  yasak park bölgesi
    3  emniyet şeridi        4  yasak bölge
    Sol tık   köşe ekle
    Enter     çokgeni kapat (ters yönde ardından 2 tıkla izin verilen yönü çiz)
    z         son köşeyi geri al        d   son bölgeyi sil
    s         kaydet                    q   çık

Var olan bir dosya verilirse içindeki bölgeler yüklenir ve üzerine eklenir.
"""

import argparse
import os

import cv2
import numpy as np

from ihlal.bolgeler import Bolge, bolgeleri_kaydet, bolgeleri_yukle
from ihlal.cizim import ETIKETLER, RENKLER, bolgeleri_ciz
from ihlal.goruntu import oku

TUS_TURU = {ord("1"): "ters_yon", ord("2"): "yasak_park",
            ord("3"): "emniyet_seridi", ord("4"): "yasak_bolge"}


class Cizici:

    def __init__(self, kare, bolgeler, olcek):
        self.kare = kare
        self.bolgeler = bolgeler
        self.olcek = olcek
        self.tur = "ters_yon"
        self.noktalar = []     # çizilmekte olan çokgen
        self.ok = None         # ters yön için ok noktaları (None = ok modunda değil)

    def tikla(self, olay, x, y, *_):
        if olay != cv2.EVENT_LBUTTONDOWN:
            return
        p = [x / self.olcek, y / self.olcek]
        if self.ok is not None:
            self.ok.append(p)
            if len(self.ok) == 2:
                self._bolge_ekle(yon_ok=self.ok)
        else:
            self.noktalar.append(p)

    def kapat(self):
        if len(self.noktalar) < 3:
            print("[!] En az 3 köşe gerekli")
            return
        if self.tur == "ters_yon":
            self.ok = []
            print("    -> Şimdi izin verilen yönü çiz: başlangıç ve bitiş noktasına tıkla")
        else:
            self._bolge_ekle()

    def _bolge_ekle(self, yon_ok=None):
        n = sum(1 for b in self.bolgeler if b.tur == self.tur) + 1
        ad = f"{self.tur}_{n}"
        self.bolgeler.append(Bolge(ad, self.tur, self.noktalar, yon_ok=yon_ok,
                                   sure_s=5.0 if self.tur == "yasak_park" else None))
        print(f"[+] Bölge eklendi: {ad}")
        self.noktalar, self.ok = [], None

    def ciz(self):
        img = self.kare.copy()
        bolgeleri_ciz(img, self.bolgeler, np.eye(3))
        renk = RENKLER[self.tur]
        pts = (np.array(self.noktalar) if self.noktalar else np.empty((0, 2))).astype(int)
        for q in pts:
            cv2.circle(img, tuple(q), 6, renk, -1)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, renk, 2)
        if self.ok:
            cv2.circle(img, tuple(np.array(self.ok[0]).astype(int)), 8, renk, -1)
        durum = f"Tur: {ETIKETLER[self.tur]}  |  1-4 tur, Enter kapat, z geri, d sil, s kaydet, q cik"
        cv2.putText(img, durum, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, durum, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        return cv2.resize(img, None, fx=self.olcek, fy=self.olcek)


def main():
    p = argparse.ArgumentParser(description="İhlal bölgesi çizim aracı")
    p.add_argument("--kare", required=True, help="Referans kare (görüntü dosyası)")
    p.add_argument("--cikti", required=True, help="Kaydedilecek bölge dosyası (.json)")
    a = p.parse_args()

    kare = oku(a.kare)
    if kare is None:
        raise SystemExit(f"[HATA] Kare okunamadı: {a.kare}")
    bolgeler = bolgeleri_yukle(a.cikti)[1] if os.path.exists(a.cikti) else []
    olcek = min(1.0, 1600 / kare.shape[1])
    c = Cizici(kare, bolgeler, olcek)

    cv2.namedWindow("Bolge Cizimi")
    cv2.setMouseCallback("Bolge Cizimi", c.tikla)
    print(__doc__)
    while True:
        cv2.imshow("Bolge Cizimi", c.ciz())
        tus = cv2.waitKey(30) & 0xFF
        if tus in TUS_TURU and not c.noktalar and c.ok is None:
            c.tur = TUS_TURU[tus]
        elif tus == 13:
            c.kapat()
        elif tus == ord("z") and c.noktalar:
            c.noktalar.pop()
        elif tus == ord("d") and c.bolgeler:
            print(f"[-] Silindi: {c.bolgeler.pop().ad}")
        elif tus == ord("s"):
            os.makedirs(os.path.dirname(os.path.abspath(a.cikti)), exist_ok=True)
            bolgeleri_kaydet(a.cikti, os.path.basename(a.kare), c.bolgeler)
            print(f"[*] Kaydedildi: {a.cikti} ({len(c.bolgeler)} bölge)")
        elif tus == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
