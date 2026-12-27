"""
Referans koordinatlarında araç takibi.

Neden hazır takipçi (BoT-SORT / ByteTrack) değil?
Bu takipçiler ardışık karelerdeki kutuları ÖRTÜŞMEYE (IoU) göre eşler.
Düşük kare hızında (7,5 FPS) otoyoldaki bir araç iki kare arasında kendi
boyu kadar yer değiştirir; kutular neredeyse hiç örtüşmez ve iz hiç
başlatılamaz. Ölçüm: 86 karelik otoyol diliminde BoT-SORT yalnızca 4 iz
üretti, en uzunu 5 kare.

Burada ise dengeleyici drone hareketini zaten çıkardığı için araçların
referans koordinatlarındaki hareketi yalnızca kendi hareketleridir. Her iz
sabit hız modeliyle bir sonraki konumunu tahmin eder; tespitler bu tahmine
MERKEZ UZAKLIĞIYLA (araç boyuna oranlı) eşlenir.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass
class _Iz:
    iz_id: int
    merkez: np.ndarray            # referans koordinatı
    boy: float                    # referans koordinatında kutu köşegeni
    hiz: np.ndarray | None = None # kare başına yer değiştirme (referans px)
    isabet: int = 1               # eşleşme sayısı
    kayip: int = 0                # art arda kaçırılan kare
    siniflar: Counter = field(default_factory=Counter)
    guven_toplam: float = 0.0     # eşleşen tespitlerin güven puanları toplamı
    onayli: bool = False          # bir kez onaylanan iz düşük puanlı tek kare yüzünden düşmez

    def tahmin(self) -> np.ndarray:
        if self.hiz is None:
            return self.merkez
        return self.merkez + self.hiz * (self.kayip + 1)

    @property
    def sinif(self) -> str:
        return self.siniflar.most_common(1)[0][0]


class Takipci:

    def __init__(self, yeni_kapi: float = 1.5, kapi: float = 0.8,
                 maks_kayip: int = 5, min_isabet: int = 3, hiz_yumusatma: float = 0.5,
                 min_ort_guven: float = 0.30, ilk_no: int = 1):
        """
        yeni_kapi    : hızı henüz bilinmeyen iz için en büyük eşleşme uzaklığı (araç boyu)
        kapi         : hızı bilinen iz için tahmine en büyük uzaklık (araç boyu)
        maks_kayip   : bu kadar kare görülmeyen iz silinir
        min_isabet   : iz bu kadar eşleşmeden sonra onaylanır (tek karelik yanlış
                       tespitler ihlal üretmesin diye)
        min_ort_guven: onay için tespit güvenlerinin ortalaması en az bu olmalı.
                       Tespit eşiği bilerek düşük (0,15) tutulur ki gerçek araçlar
                       kaçmasın; çimdeki/çatıdaki nesneler ise sürekli düşük puan
                       alır (örnek veride 0,17-0,28) ve burada elenir.
        ilk_no       : ilk izin numarası. Görüntü kesilince yeni takipçi eskisinin kaldığı
                       numaradan sürer; 1'den başlarsa yeni sahnedeki araç eski araçla
                       aynı numarayı alır, plakası ve ihlal kaydı karışırdı.
        """
        self.yeni_kapi = yeni_kapi
        self.kapi = kapi
        self.maks_kayip = maks_kayip
        self.min_isabet = min_isabet
        self.min_ort_guven = min_ort_guven
        self.hiz_yumusatma = hiz_yumusatma
        self._izler: list[_Iz] = []
        self._sonraki_id = ilk_no

    def yeni_sahne(self) -> "Takipci":
        """Görüntü kesildi: aynı ayarlarla, boş ve numaraları kaldığı yerden süren takipçi."""
        return Takipci(self.yeni_kapi, self.kapi, self.maks_kayip, self.min_isabet, self.hiz_yumusatma,
                       self.min_ort_guven, self._sonraki_id)

    def guncelle(self, merkezler, boylar, siniflar, guvenler=None) -> list[tuple[int, int, str]]:
        """
        Bir karenin tespitlerini (referans koordinatlarında) işler.
        guvenler verilmezse her tespit 1,0 güvenli sayılır.
        Döndürür: onaylı izler için (iz_id, tespit_indeksi, sinif) listesi.
        """
        merkezler = np.asarray(merkezler, dtype=np.float64).reshape(-1, 2)
        boylar = np.asarray(boylar, dtype=np.float64).reshape(-1)
        guvenler = (np.ones(len(merkezler)) if guvenler is None
                    else np.asarray(guvenler, dtype=np.float64).reshape(-1))

        eslesme = self._esle(merkezler)
        eslesen_iz = set()
        sonuc = []
        for iz_i, det_i in eslesme:
            iz = self._izler[iz_i]
            yeni_hiz = (merkezler[det_i] - iz.merkez) / (iz.kayip + 1)
            if iz.hiz is None:
                iz.hiz = yeni_hiz
            else:
                a = self.hiz_yumusatma
                iz.hiz = a * iz.hiz + (1 - a) * yeni_hiz
            iz.merkez = merkezler[det_i]
            iz.boy = 0.7 * iz.boy + 0.3 * boylar[det_i]
            iz.isabet += 1
            iz.kayip = 0
            iz.siniflar[siniflar[det_i]] += 1
            iz.guven_toplam += guvenler[det_i]
            eslesen_iz.add(iz_i)
            if (not iz.onayli and iz.isabet >= self.min_isabet
                    and iz.guven_toplam / iz.isabet >= self.min_ort_guven):
                iz.onayli = True
            if iz.onayli:
                sonuc.append((iz.iz_id, det_i, iz.sinif))

        eslesen_det = {d for _, d in eslesme}
        for i, iz in enumerate(self._izler):
            if i not in eslesen_iz:
                iz.kayip += 1
        self._izler = [iz for iz in self._izler if iz.kayip <= self.maks_kayip]

        for d in range(len(merkezler)):
            if d not in eslesen_det:
                self._izler.append(_Iz(self._sonraki_id, merkezler[d], float(boylar[d]),
                                       siniflar=Counter([siniflar[d]]),
                                       guven_toplam=float(guvenler[d])))
                self._sonraki_id += 1
        return sonuc

    def _esle(self, merkezler: np.ndarray) -> list[tuple[int, int]]:
        """Açgözlü eşleme: en yakın (tahmin, tespit) çiftinden başlayarak."""
        if not self._izler or len(merkezler) == 0:
            return []
        tahminler = np.array([iz.tahmin() for iz in self._izler])
        boylar = np.array([iz.boy for iz in self._izler])
        kapilar = np.array([self.kapi if iz.hiz is not None else self.yeni_kapi
                            for iz in self._izler])
        # Kaçırılan her kare tahmin belirsizliğini artırır
        kapilar = kapilar * (1 + 0.5 * np.array([iz.kayip for iz in self._izler]))

        uzaklik = np.linalg.norm(tahminler[:, None, :] - merkezler[None, :, :], axis=2)
        maliyet = uzaklik / boylar[:, None]
        adaylar = np.argwhere(maliyet <= kapilar[:, None])
        adaylar = sorted(adaylar.tolist(), key=lambda ij: maliyet[ij[0], ij[1]])

        kullanilan_iz, kullanilan_det, eslesme = set(), set(), []
        for i, j in adaylar:
            if i in kullanilan_iz or j in kullanilan_det:
                continue
            kullanilan_iz.add(i)
            kullanilan_det.add(j)
            eslesme.append((i, j))
        return eslesme
