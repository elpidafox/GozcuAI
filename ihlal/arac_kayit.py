"""
Arayüz için araç kaydı: hangi karede hangi araç nerede, plakası ne, kazaya karıştı mı?

Web arayüzünde videodaki araca tıklanınca plakası gösterilir ve okunan plakalar video ilerledikçe
akar. Bunun için bütün araçların kutuları kare kare saklanır; yeterince büyük görünen araçların
plakası birkaç karede okunup oylanır (plaka.plaka_oyla).

Çıktı: <cikti>/araclar.json ve <cikti>/arac/<no>.jpg (araç), <no>_plaka.jpg (plaka)
          sabit kamerada ayrıca <cikti>/araclar.csv (araç listesi: ilk görüldüğü an, plaka, fotoğraflar)
  kareler: [[no, x1, y1, x2, y2], ...] listesi, işlenen her kare için bir tane (temiz.mp4 ile aynı sıra);
           koordinatlar karenin binde biri
"""

from __future__ import annotations

import bisect
import csv
import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

from .goruntu import genisletilmis_kesit, yaz
from .kutu import bolgedekiler, en_cok_ortusen
from .plaka import plaka_oyla


@dataclass
class AracKayitAyarlari:
    min_arac_px: int = 100          # bundan dar araçta plaka okunmaz
    aralik_s: float = 0.4           # aynı aracın iki okuması arası
    en_cok_okuma: int = 20          # araç başına okuma denemesi
    buyume: float = 1.12            # okunamayan araç ancak bu kadar büyüyünce (yaklaşınca) ya da
    bekleme_s: float = 2.0          # bu kadar süre geçince yeniden denenir; uzaktayken haklar bitmesin
    yeter_okuma: int = 7            # bu kadar geçerli okumadan sonra durulur
    kare_basina: int = 3            # bir karede en çok bu kadar araç okunur (hız)
    akis_okuma: int = 2             # akışa yazmak için gereken geçerli okuma
    foto_px: int = 360              # saklanan araç fotoğrafının en büyük genişliği
    min_guven: float = 0.85         # geçerli sayılan okuma


def karisanlar(kutu, kutular: dict[int, tuple], en_fazla: int = 2) -> list[int]:
    """Kaza bölgesindeki araçlardan birbirine en yakın duran ikisi (bölgeden geçen diğerleri değil)."""
    aday = bolgedekiler(kutular, kutu)
    if not aday:
        return []
    en_iyi, ortusme = en_cok_ortusen(kutular, kutu)
    if ortusme > 0.5:      # olay kutusu tek aracın kendisi
        return [en_iyi]
    if len(aday) <= en_fazla:
        return list(aday)

    def uzaklik(a, b):     # kutular arası boşluk / ortalama boy (değiyorsa örtüşme kadar eksi)
        dx = max(a[0], b[0]) - min(a[2], b[2])
        dy = max(a[1], b[1]) - min(a[3], b[3])
        boy = (a[2] - a[0] + a[3] - a[1] + b[2] - b[0] + b[3] - b[1]) / 4
        return max(dx, dy) / max(boy, 1)
    no = list(aday)
    ciftler = [(uzaklik(aday[a], aday[b]), a, b) for n, a in enumerate(no) for b in no[n + 1:]]
    return list(min(ciftler)[1:])


class AracKaydi:
    """okuyucu: PlakaOkuyucu ya da benzeri (plakayi_bul, oku_ham, bicimle); None ise plaka okunmaz."""

    def __init__(self, cikti: str, fps: float, okuyucu=None, ayarlar: AracKayitAyarlari | None = None):
        self.cikti, self.fps, self.okuyucu = cikti, fps, okuyucu
        self.ayarlar = ayarlar or AracKayitAyarlari()
        self.klasor = os.path.join(cikti, "arac")
        self.kareler: list[list] = []
        self.zamanlar: list[float] = []
        self.araclar: dict[int, dict] = {}
        self._sahne_bas = 0      # bu sahnenin ilk karesi
        self._boyut = (1, 1)

    def sahne_degisti(self) -> None:
        self._sahne_bas = len(self.kareler)

    def guncelle(self, t: float, kare: np.ndarray, izler) -> list[tuple[int, str]]:
        """Her karede, çizimden önce çağrılır. Döner: plakası bu karede belli olan araçlar (no, metin)."""
        a = self.ayarlar
        h, w = kare.shape[:2]
        self._boyut = (w, h)
        satir, aday = [], []
        for iz in izler:
            no = iz.iz_id
            x1, y1, x2, y2 = (float(v) for v in iz.kutu)
            satir.append([no, round(1000 * x1 / w), round(1000 * y1 / h), round(1000 * x2 / w), round(1000 * y2 / h)])
            d = self.araclar.setdefault(no, {"t": t, "son": -1e9, "deneme": 0, "okumalar": [], "kesit": {},
                                             "foto": None, "alan": 0.0, "akista": False, "olay": None, "plaka_t": None,
                                             "okunmayan": None, "kotu_en": 0.0})
            self._fotografla(d, kare, (x1, y1, x2, y2))
            gecerli = sum(g >= a.min_guven for _, g in d["okumalar"])
            if (self.okuyucu is not None and x2 - x1 >= a.min_arac_px and t - d["son"] >= a.aralik_s
                    and d["deneme"] < a.en_cok_okuma and gecerli < a.yeter_okuma
                    and (x2 - x1 >= a.buyume * d["kotu_en"] or t - d["son"] >= a.bekleme_s)):
                aday.append((-(x2 - x1), no, (x1, y1, x2, y2)))      # önce en yakındaki araç
        self.kareler.append(satir)
        self.zamanlar.append(t)
        yeni = []
        for _, no, kutu in sorted(aday)[:a.kare_basina]:
            d = self.araclar[no]
            d["son"] = t
            d["deneme"] += 1
            metin, guven = self.okuyucu.oku_ham(kare, kutu)
            gecerli = bool(metin) and guven >= a.min_guven
            if not gecerli or guven > d["kesit"].get(metin, (0.0, None))[0]:
                p, _ = self.okuyucu.plakayi_bul(kare, kutu)
                if p is not None and gecerli:
                    d["kesit"][metin] = (guven, p.copy())
                elif p is not None and (d["okunmayan"] is None or p.shape[1] > d["okunmayan"].shape[1]):
                    d["okunmayan"] = p.copy()      # metin okunamasa da görevli fotoğrafa bakabilir
            d["kotu_en"] = 0.0 if gecerli else kutu[2] - kutu[0]
            if not gecerli:
                continue
            d["okumalar"].append((metin, guven))
            if d["plaka_t"] is None:
                d["plaka_t"] = t
            if not d["akista"] and len(d["okumalar"]) >= a.akis_okuma:
                metin, _ = self._oyla(d)
                if metin:
                    d["akista"] = True
                    yeni.append((no, metin))
        return yeni

    def _fotografla(self, d, kare, kutu) -> None:
        """Aracın en büyük göründüğü (kadrajdan taşmayan) anın fotoğrafı."""
        h, w = kare.shape[:2]
        x1, y1, x2, y2 = kutu
        tasiyor = x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2
        alan = (x2 - x1) * (y2 - y1) * (0.4 if tasiyor else 1.0)
        if alan < 1.15 * d["alan"]:
            return
        k = genisletilmis_kesit(kare, kutu, 0.08)
        if not k.size:
            return
        o = min(1.0, self.ayarlar.foto_px / k.shape[1])
        if o < 1 and min(k.shape[:2]) * o >= 1:
            k = cv2.resize(k, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
        # JPEG olarak tutulur: uzun kayıtta binlerce aracın ham görüntüsü belleği dolduruyordu
        d["foto"] = cv2.imencode(".jpg", k, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        d["alan"] = alan

    def olay(self, tur: str, t: float, iz_id: int, kutu) -> list[int]:
        """Olaya karışan araçları işaretler. t: olay anı (alarm sonradan doğrulanmış olabilir)."""
        bas = self._sahne_bas
        if len(self.kareler) <= bas:
            return []
        i = max(bas, self._kare_no(t))
        w, h = self._boyut
        kutular = {k[0]: (k[1] * w / 1000, k[2] * h / 1000, k[3] * w / 1000, k[4] * h / 1000) for k in self.kareler[i]}
        secilen = [iz_id] if iz_id and iz_id in self.araclar else karisanlar(kutu, kutular)
        for s in secilen:
            d = self.araclar[s]
            if d["olay"] is None or (tur == "kaza" and d["olay"]["tur"] != "kaza"):
                d["olay"] = {"tur": tur, "t": round(t, 2), "kare": i}
        return secilen

    def _kare_no(self, t: float) -> int:
        """t anına en yakın karenin sırası (zamanlar artan sırada)."""
        i = bisect.bisect_left(self.zamanlar, t)
        if i > 0 and (i == len(self.zamanlar) or t - self.zamanlar[i - 1] <= self.zamanlar[i] - t):
            i -= 1
        return i

    def _oyla(self, d) -> tuple[str, bool]:
        """(metin, biçim dışı mı)"""
        bicimli = [self.okuyucu.bicimle(m, g) for m, g in d["okumalar"]]
        metin = plaka_oyla(bicimli)
        if metin:
            return metin, False
        return plaka_oyla(d["okumalar"]), True

    def yaz(self) -> str:
        os.makedirs(self.klasor, exist_ok=True)
        ilk = {}
        for i, satir in enumerate(self.kareler):
            for k in satir:
                ilk.setdefault(k[0], i)
        cikti = {}
        for no, d in self.araclar.items():
            metin, disi = self._oyla(d) if d["okumalar"] else ("", False)
            k = {"kare": ilk[no]}
            if d["foto"] is not None:
                d["foto"].tofile(os.path.join(self.klasor, f"{no}.jpg"))
                k["foto"] = f"arac/{no}.jpg"
            if metin:
                k["plaka"] = metin
                k["plaka_kare"] = self._kare_no(d["plaka_t"])
                if disi and getattr(self.okuyucu, "bicim", None) is not None:
                    k["bicim_disi"] = True
            p = d["okunmayan"]
            if d["kesit"]:
                # oylanan metne en çok benzeyen okumanın görüntüsü (araçtaki başka bir yazı olmasın)
                en = max(d["kesit"], key=lambda m: (sum(x == y for x, y in zip(m, metin)), d["kesit"][m][0]))
                p = d["kesit"][en][1]
            if p is not None:
                o = max(1.0, 240 / p.shape[1])
                yaz(os.path.join(self.klasor, f"{no}_plaka.jpg"),
                    cv2.resize(p, None, fx=o, fy=o, interpolation=cv2.INTER_CUBIC), 95)
                k["plaka_foto"] = f"arac/{no}_plaka.jpg"
            if d["olay"]:
                k["olay"] = d["olay"]
            cikti[no] = k
        yol = os.path.join(self.cikti, "araclar.json")
        with open(yol, "w", encoding="utf-8") as f:
            json.dump({"fps": self.fps, "en": self._boyut[0], "boy": self._boyut[1], "araclar": cikti,
                       "kareler": self.kareler}, f, ensure_ascii=False, separators=(",", ":"))
        if self.okuyucu is not None:
            self._csv_yaz(cikti)
        return yol

    def _csv_yaz(self, araclar: dict) -> None:
        """Bütün araçlar, ilk görülme sırasıyla. Plakası okunamayan araç da yazılır: plaka fotoğrafı varsa
        görevli plakayı oradan okuyabilir."""
        an = lambda i: round(self.zamanlar[i], 2)   # noqa: E731
        with open(os.path.join(self.cikti, "araclar.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["arac_no", "ilk_gorulme_s", "plaka", "plaka_bicime_uymuyor", "plaka_okunan_an_s",
                        "arac_fotografi", "plaka_fotografi", "olay", "olay_zamani_s"])
            for no, k in sorted(araclar.items(), key=lambda x: (x[1]["kare"], x[0])):
                olay = k.get("olay") or {}
                w.writerow([no, an(k["kare"]), k.get("plaka", ""), 1 if k.get("bicim_disi") else "",
                            an(k["plaka_kare"]) if "plaka_kare" in k else "", k.get("foto", ""),
                            k.get("plaka_foto", ""), olay.get("tur", ""), olay.get("t", "")])
