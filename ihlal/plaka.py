"""
İhlal yapan aracın plakasını okur (sabit kamera / MOBESE; drone'dan plaka görünmez).

1. Aracın kutusu (biraz genişletilerek) kesilir; plaka tespit modeli (modeller/plaka.pt,
   YOLO26, açık lisanslı plaka veri setiyle eğitildi) kesitte plakayı bulur. Yandan görünen
   araçta model jantı plaka sanabiliyor: en/boy oranı plakaya benzemeyen kutular elenir.
2. Plaka, plakaya özel OCR ile okunur (fast-plate-ocr, MIT, global plaka modeli). Yoksa
   EasyOCR'a düşülür. Gaithersburg 8K videosunda EasyOCR okunaklı plakalarda bile çoğunlukla
   boş/yanlış döndü (6CS6066 -> 6056066).
3. Tek kare güvenilir değil: Karol Majek 4K videosunda (Polonya plakaları) güven >= 0,95 olan
   tek kare okumalarının gözle karar verilebilen 26'sından 10'u yanlıştı (I/1, J/3, B/8, O/D).
   Bu yüzden ihlalden sonraki karelerde de okunup karakter karakter oylanır (PlakaOylayici):
   aynı örnekte okunan araç 28 -> 72, karar verilebilenlerde doğruluk %62 -> %81.
Okunamazsa ya da güven düşükse boş döner: plaka okuma ihlal kararını etkilemez, yalnızca
kanıta eklenir; yanlış plaka yazmaktansa boş bırakmak tercih edilir.
"""

from __future__ import annotations

import glob
import os
import re

import cv2
import numpy as np

from .goruntu import genisletilmis_kesit

# OCR'ın birbirine karıştırdığı harf/rakam çiftleri (Karol Majek 4K'da görülen: I/1, J/3, B/8, O/D)
_HARFTEN_RAKAM = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "J": "3", "A": "4",
                  "S": "5", "G": "6", "T": "7", "B": "8"}
_RAKAMDAN_HARF = {"0": "O", "1": "I", "2": "Z", "3": "J", "4": "A", "5": "S", "6": "G", "7": "T",
                  "8": "B"}
_TR_HARFLER = set("ABCDEFGHIJKLMNOPRSTUVYZ")   # Q, W, X ve Türkçe karakterler kullanılmaz


def tr_plaka_duzelt(metin: str, en_cok_duzeltme: int = 2) -> str:
    """Türk plaka biçimine uydurur; uymuyorsa "" döner.

    Biçim: il kodu (01-81) + 1 harf + 4 rakam | 2 harf + 3-4 rakam | 3 harf + 2-3 rakam.
    Harf beklenen yerdeki rakam harfe, rakam beklenen yerdeki harf rakama çevrilir
    (yalnızca OCR'ın karıştırdığı çiftler); en az çeviri gerektiren biçim seçilir.
    """
    s = re.sub(r"[^A-Z0-9]", "", metin.upper())
    en_iyi, en_iyi_maliyet = "", en_cok_duzeltme + 1
    for n_harf, rakamlar in ((1, (4,)), (2, (3, 4)), (3, (2, 3))):
        for n_rakam in rakamlar:
            if len(s) != 2 + n_harf + n_rakam:
                continue
            sinif = "R" * 2 + "H" * n_harf + "R" * n_rakam
            cikti, maliyet = [], 0
            for c, k in zip(s, sinif):
                if k == "R" and not c.isdigit():
                    c, maliyet = _HARFTEN_RAKAM.get(c), maliyet + 1
                elif k == "H" and c.isdigit():
                    c, maliyet = _RAKAMDAN_HARF.get(c), maliyet + 1
                if c is None or (k == "H" and c not in _TR_HARFLER):
                    break
                cikti.append(c)
            else:
                aday = "".join(cikti)
                if 1 <= int(aday[:2]) <= 81 and maliyet < en_iyi_maliyet:
                    en_iyi, en_iyi_maliyet = aday, maliyet
    return en_iyi


BICIMLER = {"TR": tr_plaka_duzelt}


class PlakaOkuyucu:

    def __init__(self, model_yolu: str, cihaz: str = "cuda", conf: float = 0.3,
                 min_plaka_px: int = 14, min_ocr_guven: float = 0.95, min_en_boy: float = 1.6,
                 ocr_modeli: str = "cct-s-v2-global-model", bicim: str | None = None):
        from .cikarim import model_yukle
        self.model = model_yukle(model_yolu)
        self.cihaz, self.conf = cihaz, conf
        self.min_plaka_px, self.min_ocr_guven, self.min_en_boy = min_plaka_px, min_ocr_guven, min_en_boy
        self.ocr_modeli = ocr_modeli
        # Ülke plaka biçimi (ör. "TR"): okuma biçime uydurulur, uymayan okuma atılır
        self.bicim = BICIMLER[bicim] if bicim else None
        self._ocr = None   # OCR ilk kullanımda yüklenir (birkaç saniye sürer)
        self._easyocr = False
        # Aynı karede aynı aracı üç kayıt ayrı ayrı okuyabiliyor (ihlal oylaması, olay fotoğrafı, araç kaydı):
        # plaka tespiti ve OCR araç başına karede bir kez çalışır
        self._kare = None
        self._bulunan: dict[tuple, tuple] = {}
        self._okunan: dict[tuple, tuple] = {}

    def _okuyucu(self):
        if self._ocr is None:
            try:
                from fast_plate_ocr import LicensePlateRecognizer
                yerel = os.environ.get("GOZCU_OCR")   # taşınabilir sürüm: model dosyaları yanında, indirme yok
                if yerel:
                    self._ocr = LicensePlateRecognizer(
                        device="cpu", onnx_model_path=glob.glob(os.path.join(yerel, "*.onnx"))[0],
                        plate_config_path=glob.glob(os.path.join(yerel, "*.yaml"))[0])
                else:
                    from onnxruntime import get_available_providers
                    kart = self.cihaz == "cuda" and "CUDAExecutionProvider" in get_available_providers()
                    self._ocr = LicensePlateRecognizer(self.ocr_modeli, device="cuda" if kart else "cpu")
            except ImportError:
                import easyocr
                self._ocr = easyocr.Reader(["en"], gpu=(self.cihaz == "cuda"), verbose=False)
                self._easyocr = True
        return self._ocr

    def plakayi_bul(self, kare: np.ndarray, kutu) -> tuple[np.ndarray | None, float]:
        """Karedeki aracın (kutu %10 genişletilir) plaka görüntüsü ve tespit güveni; yoksa (None, 0)."""
        if self._kare is not kare:
            self._kare, self._bulunan, self._okunan = kare, {}, {}
        anahtar = tuple(kutu)
        if anahtar not in self._bulunan:
            kesit = genisletilmis_kesit(kare, kutu, 0.1)
            self._bulunan[anahtar] = self.plaka_bul(kesit) if kesit.size else (None, 0.0)
        return self._bulunan[anahtar]

    def plaka_bul(self, kesit: np.ndarray) -> tuple[np.ndarray | None, float]:
        """Araç kesitinde plaka görüntüsü ve tespit güveni; yoksa (None, 0)."""
        r = self.model.predict(kesit, conf=self.conf, imgsz=640, device=self.cihaz,
                               half=(self.cihaz == "cuda"), verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return None, 0.0
        kutular = r.boxes.xyxy.cpu().numpy()
        guven = r.boxes.conf.cpu().numpy()
        en_boy = (kutular[:, 2] - kutular[:, 0]) / np.maximum(kutular[:, 3] - kutular[:, 1], 1)
        for i in np.argsort(-guven):
            if en_boy[i] < self.min_en_boy:
                continue
            x1, y1, x2, y2 = kutular[i].astype(int)
            plaka = kesit[max(0, y1):y2, max(0, x1):x2]
            if plaka.size and plaka.shape[1] >= self.min_plaka_px:
                return plaka, float(guven[i])
        return None, 0.0

    def oku(self, kare: np.ndarray, kutu) -> str:
        metin, guven = self.oku_guvenli(kare, kutu)
        return metin if guven >= self.min_ocr_guven else ""

    def oku_guvenli(self, kare: np.ndarray, kutu) -> tuple[str, float]:
        """Plaka metni ve OCR güveni (0-1); okunamazsa ("", 0). Ülke biçimi varsa ona uydurulur."""
        return self.bicimle(*self.oku_ham(kare, kutu))

    def oku_ham(self, kare: np.ndarray, kutu) -> tuple[str, float]:
        """Biçim uygulanmamış okuma (biçime uymayan yabancı plakalar için de metin verir)."""
        plaka, _ = self.plakayi_bul(kare, kutu)
        if plaka is None:
            return "", 0.0
        anahtar = tuple(kutu)
        if anahtar not in self._okunan:
            self._okunan[anahtar] = self._metin(plaka)
        return self._okunan[anahtar]

    def _metin(self, plaka: np.ndarray) -> tuple[str, float]:
        ocr = self._okuyucu()
        if self._easyocr:
            # EasyOCR küçük metinde zayıf: plaka en az 200 px genişliğe büyütülür
            olcek = max(1.0, 200 / plaka.shape[1])
            plaka = cv2.resize(plaka, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_CUBIC)
            sonuc = ocr.readtext(plaka, detail=1, paragraph=False)
            secilen = [(m, g) for _, m, g in sorted(sonuc, key=lambda s: s[0][0][0]) if g >= 0.3]
            if not secilen:
                return "", 0.0
            metin = re.sub(r"[^A-Z0-9]", "", " ".join(m for m, _ in secilen).upper())
            return metin, float(np.mean([g for _, g in secilen]))
        tahmin = ocr.run(plaka, return_confidence=True)[0]
        olasilik = tahmin.char_probs
        if olasilik is None or not len(olasilik):
            return "", 0.0
        metin = re.sub(r"[^A-Z0-9]", "", tahmin.plate.upper())
        return (metin, float(np.mean(olasilik))) if metin else ("", 0.0)

    def bicimle(self, metin: str, guven: float) -> tuple[str, float]:
        bicim = getattr(self, "bicim", None)
        if bicim is not None:
            metin = bicim(metin)
        return (metin, guven) if metin else ("", 0.0)


def plaka_oyla(okumalar: list[tuple[str, float]], min_tek: float = 0.95,
               min_coklu: float = 0.85) -> str:
    """Bir aracın birkaç karedeki okumalarından tek plaka çıkarır.

    Tek karede tek karakter hataları olabiliyor (5EM3571 / 5FM3571). Güveni min_coklu'nun
    üstündeki okumalar arasında en sık uzunluk seçilir, her karakter konumu güvenle ağırlıklı
    oyla belirlenir. Tek okuma varsa yalnızca güveni min_tek'in üstündeyse kabul edilir
    (tek kare kuralıyla aynı); en az iki uyumlu okuma daha düşük güveni telafi eder.
    """
    aday = [(m, g) for m, g in okumalar if m and g >= min_coklu]
    if not aday:
        return ""
    uzunluk: dict[int, float] = {}
    for m, g in aday:
        uzunluk[len(m)] = uzunluk.get(len(m), 0.0) + g
    L = max(uzunluk, key=lambda k: (uzunluk[k], k))
    aday = [(m, g) for m, g in aday if len(m) == L]
    if len(aday) == 1:
        m, g = aday[0]
        return m if g >= min_tek else ""
    sonuc = []
    for i in range(L):
        oy: dict[str, float] = {}
        for m, g in aday:
            oy[m[i]] = oy.get(m[i], 0.0) + g
        sonuc.append(max(oy, key=oy.get))
    return "".join(sonuc)


class PlakaOylayici:
    """İhlal yapan aracın plakasını ihlal anından sonra da birkaç karede okur ve oylar.

    Plaka ihlal anında bulanık / eğik / kısmen kapalı olabilir; araç birkaç saniye daha
    görünür kaldığından sonraki karelerde de okunur. Pencere dolunca ya da araç
    kaybolunca sonuç kesinleşir.
    """

    def __init__(self, okuyucu: PlakaOkuyucu, pencere_s: float = 3.0, aralik_s: float = 0.2,
                 max_okuma: int = 12, kayip_s: float = 1.0):
        self.okuyucu = okuyucu
        self.pencere_s, self.aralik_s = pencere_s, aralik_s
        self.max_okuma, self.kayip_s = max_okuma, kayip_s
        self._acik: dict[int, dict] = {}   # iz_id -> {bas, son_okuma, son_gorulme, okumalar}

    def baslat(self, iz_id: int, kare: np.ndarray, kutu, t: float) -> None:
        if iz_id in self._acik:
            return   # aynı araç ikinci ihlal yaptı: oylama zaten sürüyor
        self._acik[iz_id] = {"bas": t, "son_okuma": t, "son_gorulme": t,
                             "okumalar": [self.okuyucu.oku_guvenli(kare, kutu)]}

    def guncelle(self, kare: np.ndarray, izler, t: float) -> dict[int, str]:
        """Bu karede görünen açık araçları okur; kesinleşenleri {iz_id: plaka} döndürür."""
        kutular = {iz.iz_id: iz.kutu for iz in izler}
        biten = {}
        for iz_id, d in list(self._acik.items()):
            if iz_id in kutular:
                d["son_gorulme"] = t
                if (t - d["son_okuma"] >= self.aralik_s and t - d["bas"] <= self.pencere_s
                        and len(d["okumalar"]) < self.max_okuma):
                    d["okumalar"].append(self.okuyucu.oku_guvenli(kare, kutular[iz_id]))
                    d["son_okuma"] = t
            if (t - d["bas"] > self.pencere_s or t - d["son_gorulme"] > self.kayip_s
                    or len(d["okumalar"]) >= self.max_okuma):
                biten[iz_id] = self._kapat(iz_id)
        return biten

    def hepsini_bitir(self) -> dict[int, str]:
        return {iz_id: self._kapat(iz_id) for iz_id in list(self._acik)}

    def _kapat(self, iz_id: int) -> str:
        d = self._acik.pop(iz_id)
        return plaka_oyla(d["okumalar"], min_tek=self.okuyucu.min_ocr_guven)
