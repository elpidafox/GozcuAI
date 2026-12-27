"""
Plaka görüntüsü: kaza ve kırmızı ışık olaylarında ilgili aracın ve plakasının fotoğrafı.

Plaka metni (plaka.py) okunamasa bile görüntü kanıt olarak saklanır; görevli plakayı fotoğraftan
okuyabilir. Olay anındaki kare en iyisi olmayabilir (araç uzakta, bulanık, plaka eğik): olaydan
sonra `pencere_s` boyunca her `aralik_s`'de aracın kesiti puanlanır, en iyisi yazılır.

Puan: plaka modeli plakayı bulduysa plaka genişliği (px) x güven x keskinlik; bulamadıysa
araç kutusunun alanı x keskinlik (çok küçük ağırlıkla, plakalı kare her zaman önce gelir).
Keskinlik: Laplace varyansı (bulanık karede düşük).

Hangi araç?
  - kırmızı ışık, duran araç: olayın kendi izi (iz_id) ya da olay kutusuyla en çok örtüşen iz
  - kaza (bölge kutusu): bölgeyle kesişen izler, en büyük `en_fazla_arac` tanesi
Çıktı: <cikti>/plaka/<olay>_arac<N>.jpg (araç), <olay>_arac<N>_plaka.jpg (plaka, büyütülmüş)
ve <cikti>/plakalar.csv.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass

import cv2
import numpy as np

from .goruntu import genisletilmis_kesit, yaz
from .kutu import bolgedekiler, en_cok_ortusen


@dataclass
class PlakaKayitAyarlari:
    pencere_s: float = 3.0
    aralik_s: float = 0.25
    en_fazla_arac: int = 3          # kaza bölgesinde en çok bu kadar araç
    pay: float = 0.1                # araç kesitinin her yönde genişletme oranı
    plaka_en_az_px: int = 240       # plaka kesiti en az bu genişliğe büyütülür
    min_arac_px: int = 24           # bundan küçük araçların görüntüsü alınmaz


def keskinlik(g: np.ndarray) -> float:
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def olay_araclari(tur: str, iz_id: int, kutu, izler, en_fazla: int) -> list[int]:
    """Olayla ilgili araç izleri (iz_id listesi)."""
    kutular = {iz.iz_id: tuple(iz.kutu) for iz in izler}
    if iz_id and iz_id in kutular:
        return [iz_id]
    if not kutular:
        return []
    if tur == "kaza" and iz_id == 0 and kutu is not None:
        # duran araç olayında kutu tek araçtır: en çok örtüşen
        en_iyi, ortusme = en_cok_ortusen(kutular, kutu)
        if ortusme > 0.5:
            return [en_iyi]
        aday = bolgedekiler(kutular, kutu)
        return sorted(aday, key=lambda i: -(aday[i][2] - aday[i][0]) * (aday[i][3] - aday[i][1]))[:en_fazla]
    en_iyi, ortusme = en_cok_ortusen(kutular, kutu)
    return [en_iyi] if ortusme > 0.3 else []


class PlakaKayitci:
    """
    okuyucu: PlakaOkuyucu ya da benzeri (plakayi_bul, oku_ham, bicimle); yoksa yalnızca araç görüntüsü kaydedilir.
    Ülke biçimine uyan okuma çıkmazsa ham okumaların oyu "bicim_disi_metin"e yazılır (yabancı plaka: görevli
    fotoğrafla karşılaştırır).
    """

    def __init__(self, cikti: str, okuyucu=None, ayarlar: PlakaKayitAyarlari | None = None):
        self.klasor = os.path.join(cikti, "plaka")
        self.csv_yol = os.path.join(cikti, "plakalar.csv")
        self.okuyucu = okuyucu
        self.ayarlar = ayarlar or PlakaKayitAyarlari()
        if os.path.exists(self.csv_yol):      # aynı çıktı klasörüne yeniden çalıştırma
            os.remove(self.csv_yol)
        self._acik: list[dict] = []
        self.kayitlar: list[dict] = []

    # --- olay ---
    def olay(self, ad: str, tur: str, t: float, iz_id: int, kutu, izler, olay_t: float | None = None) -> int:
        """Olayı açar (t: şimdi, pencere buradan başlar; olay_t: olayın kendi zamanı, geçmişte olabilir).
        Döner: izlenecek araç sayısı."""
        araclar = olay_araclari(tur, iz_id, kutu, izler, self.ayarlar.en_fazla_arac)
        for i in araclar:
            if any(d["iz_id"] == i and d["ad"] == ad for d in self._acik):
                continue
            self._acik.append({"ad": ad, "tur": tur, "t_olay": t, "olay_t": t if olay_t is None else olay_t, "iz_id": i, "son": -1e9,
                               "gorulme": t, "en_iyi": None, "okumalar": []})
        return len(araclar)

    def _puanla(self, kare, kutu):
        a = self.ayarlar
        if min(kutu[2] - kutu[0], kutu[3] - kutu[1]) < a.min_arac_px:
            return None
        kesit = genisletilmis_kesit(kare, kutu, a.pay)
        if kesit.size == 0:
            return None
        plaka, guven = self.okuyucu.plakayi_bul(kare, kutu) if self.okuyucu is not None else (None, 0.0)
        if plaka is not None and plaka.size:
            puan = 1e6 + plaka.shape[1] * guven * min(keskinlik(plaka), 2000.0)
        else:
            plaka = None
            puan = kesit.shape[0] * kesit.shape[1] * min(keskinlik(kesit), 2000.0) * 1e-6
        return {"puan": puan, "arac": kesit.copy(), "plaka": None if plaka is None else plaka.copy(),
                "guven": guven, "kutu": tuple(int(v) for v in kutu)}

    def guncelle(self, t: float, kare: np.ndarray, izler) -> list[dict]:
        """Her karede (çizimden önce, temiz kareyle) çağrılır. Döner: bu karede kesinleşen kayıtlar."""
        a = self.ayarlar
        kutular = {iz.iz_id: tuple(iz.kutu) for iz in izler}
        biten = []
        for d in list(self._acik):
            if d["iz_id"] in kutular:
                d["gorulme"] = t
            if d["iz_id"] in kutular and t - d["son"] >= a.aralik_s and t - d["t_olay"] <= a.pencere_s:
                d["son"] = t
                p = self._puanla(kare, kutular[d["iz_id"]])
                if p is not None and p["plaka"] is not None:
                    # plakanın görüldüğü her karede okunur, sonunda karakter karakter oylanır (plaka.plaka_oyla)
                    d["okumalar"].append(self.okuyucu.oku_ham(kare, kutular[d["iz_id"]]))
                if p is not None and (d["en_iyi"] is None or p["puan"] > d["en_iyi"]["puan"]):
                    d["en_iyi"] = p
                    p["zaman"] = t
            if t - d["t_olay"] > a.pencere_s or t - d["gorulme"] > 1.0:
                biten.append(self._kapat(d))
        return [b for b in biten if b]

    def hepsini_bitir(self) -> list[dict]:
        return [b for b in (self._kapat(d) for d in list(self._acik)) if b]

    def _kapat(self, d) -> dict | None:
        self._acik.remove(d)
        p = d["en_iyi"]
        if p is None:
            return None
        if d["okumalar"]:
            from .plaka import plaka_oyla
            okumalar = [self.okuyucu.bicimle(m, g) for m, g in d["okumalar"]]
            p["metin"] = plaka_oyla(okumalar)
            p["metin_guven"] = max((g for m, g in okumalar if m == p["metin"]), default=0.0)
            if not p["metin"]:
                p["ham"] = plaka_oyla(d["okumalar"])
        os.makedirs(self.klasor, exist_ok=True)
        kok = f"{d['ad']}_arac{d['iz_id']}"
        arac_ad = kok + ".jpg"
        yaz(os.path.join(self.klasor, arac_ad), p["arac"], 95)
        plaka_ad = ""
        if p["plaka"] is not None:
            pl = p["plaka"]
            o = max(1.0, self.ayarlar.plaka_en_az_px / max(pl.shape[1], 1))
            pl = cv2.resize(pl, None, fx=o, fy=o, interpolation=cv2.INTER_CUBIC) if o > 1 else pl
            plaka_ad = kok + "_plaka.jpg"
            yaz(os.path.join(self.klasor, plaka_ad), pl, 95)
        k = {"olay": d["ad"], "tur": d["tur"], "olay_zamani_s": round(d["olay_t"], 2),
             "goruntu_zamani_s": round(p["zaman"], 2), "arac_id": d["iz_id"],
             "arac_goruntusu": "plaka/" + arac_ad, "plaka_goruntusu": ("plaka/" + plaka_ad) if plaka_ad else "",
             "plaka_bulundu": int(bool(plaka_ad)), "plaka_tespit_guveni": round(float(p["guven"]), 3),
             "plaka_metni": p.get("metin", "") or "", "ocr_guveni": round(float(p.get("metin_guven", 0.0)), 3),
             "bicim_disi_metin": p.get("ham", "") or ""}
        yeni = not os.path.exists(self.csv_yol)
        with open(self.csv_yol, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(k))
            if yeni:
                w.writeheader()
            w.writerow(k)
        self.kayitlar.append(k)
        return k
