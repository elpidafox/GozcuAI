"""
Kaza (çarpışma) sınıflandırıcısı: araç kümelerinin hareket görüntüsünden kaza / normal. Sabit kamera.

kaza.py'deki kural izlerdeki imzaya bakar (dik açıyla temas + duruş); arkadan çarpma, tek araçlı
kaza ve iz kopması kuralı kaçırtır. Bu modül görüntünün kendisine bakar:

  1. Aday bölge: birbirine yakın araçların kümesi (tek araç da küme sayılır: devrilme, bariyere
     çarpma). Bölge kümeyi saran kutunun 1,6 katı kare.
  2. Hareket görüntüsü: bölgenin (t - 2d, t - d, t) gri kareleri üç kanala, d = 0,16 sn
     (kavga.py ile aynı yöntem).
  3. YOLO26s-cls (kaza / normal), ACCIDENT veri setiyle (2027 gerçek trafik kamerası kazası,
     Kaggle lisansı CC BY-NC-SA 4.0, ticari olmayan kullanım) eğitildi; olumsuz örnekler aynı videolardaki olağan trafik kümeleri.
     Bkz. egitim/kaza_veri_hazirla.py.
  4. Karar: aynı bölgenin son `pencere` sınıflandırmasının ortalaması eşiği geçerse olay yazılır.

Sabit kamerada varsayılanda AÇIK (calistir.py --kaza-sinif-kapali ile kapanır). Ölçüm: egitim/kaza_sinif_olc.py
  - 22.11 ilk model (kesitte %86): 150 doğrulama videosunda kazaların %27-34'ü, trafikte 100-240 yanlış alarm
  - Duruş doğrulaması (durus_dogrulandi): alarmdan sonra bölgede, alarmdan önce orada olmayan bir araç en az
    durma_s boyunca durmalı. Trafik yanlış alarmını ~4 kat azalttı.
  - 24.11 zor olumsuz örneklerle (egitim/kaza_zor_olumsuz.py, 4.768 bölge) yeniden eğitim + duruş:
    doğrulama 39/150, trafikte 14 yanlış alarm (16,6 dk); TEST (bir kez) 52/201 = %26.
  - 0,8 sn bağlamlı model (aralik_s=0,4) ve iki modelin birleşimi daha iyi olmadı.
  Kaçırma nedenleri (doğrulama): 34 model emin değil, 30 duruş doğrulaması eledi, 24 kaza anında araç
  tespit edilemedi (aday bölge yok), 20 tek turluk yüksek olasılık pencerede düştü.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .bolge_izleme import BolgeIzleyici
from .kavga import bolge_kutusu, kume_bul

TUR = "kaza"
ARALIK_S = 0.16
BOYUT = 256
BOLGE_KAT = 1.6
YAKIN_BOY = 1.0      # iki aracın merkezleri arası / ortalama yükseklik
MIN_BOLGE_ORANI = 0.08   # bölge kenarı / kare kısa kenarı: uzaktaki küçük kümenin görüntüsü bulanık


def arac_kumeleri(kutular: np.ndarray, yakin_boy: float = YAKIN_BOY) -> list[list[int]]:
    """Yakın araç kümeleri; tek araç da bir kümedir."""
    if len(kutular) == 0:
        return []
    return kume_bul(np.asarray(kutular, float).reshape(-1, 4), yakin_boy, en_az=1)


@dataclass
class KazaSinifAyarlari:
    min_guven: float = 0.15     # düşük güvenli araçlar da aday (24.11: val 39 -> 45/150, trafik yanlış 14 -> 16)
    aralik_s: float = ARALIK_S     # hareket görüntüsü kanalları arası süre (modelin eğitildiği değer)
    # 29.11: küçük (uzak) kümeler de sınıflanır, eşik yükseltildi; duran araç kuralıyla birlikte
    # doğrulama 54 -> 57/150, test 68 -> 70/201, trafik yanlış alarmı aynı (21)
    min_boy_orani: float = 0.05
    pencere: int = 2
    esik: float = 0.97
    eslesme_boy: float = 1.0
    tekrar_s: float = 10.0
    en_fazla_bolge: int = 16       # bir karede en fazla bu kadar küme (en büyükler); 12 iken doğrulamada 57 -> 56 (29.11)
    tta: bool = False              # bölge aynalanmış haliyle de sınıflanır, olasılıkların ortalaması alınır
    # Duruş doğrulaması: gerçek çarpışmadan sonra araç(lar) olay yerinde durur. Alarm hemen yazılmaz;
    # en geç dogrulama_s içinde bölgede, alarmdan ÖNCE orada olmayan bir aracın en az durma_s
    # kıpırdamadan durduğu görülürse yazılır (hızlı geçen, dönen, örtüşen araçlar durmaz; kırmızıda
    # bekleyen ya da park etmiş araç alarmdan önce de oradadır).
    durus_dogrulama: bool = True
    # Model art arda dogrulamasiz_pencere tur bu eşiğin üstündeyse duruş beklenmeden yazılır (araç durmadan
    # kaçan, kadrajdan çıkan, tespit edilemeyen kazalar). 01.12 (1280): val 57 -> 64/150, trafik yanlış 25 -> 30.
    dogrulamasiz_esik: float = 0.999
    dogrulamasiz_pencere: int = 3       # 0: kapalı
    dogrulama_s: float = 8.0       # 29.11: 4 -> 8 sn, doğrulama 57 -> 59/150, test 70 -> 78/201, trafik yanlış 16 -> 19
    durma_s: float = 1.0
    durma_tolerans: float = 0.1   # kutu yüksekliği oranı: bu kadar kayan araç "duruyor" sayılır
    yeni_gelen_pay: float = 0.5    # alarmdan 1 sn önce bu kadar (yükseklik) yakınında araç yoksa yeni gelmiştir
    yeni_gelen_gecmis_s: float = 1.0   # >0: alarmdan önceki bu kadar sürenin karelerinin yarısında orada araç
                                       # görüldüyse yeni değildir (önünden yaya geçen park aracı; 0 = kapalı).
                                       # 01.12 (1280): val 56 -> 57/150, trafik yanlış 19 -> 18; test 76 -> 77/201


def topluluk_ayarlari() -> KazaSinifAyarlari:
    """Beş modelin ortalaması için: 03.12 doğrulama 64/150 (tek modelle aynı), trafik yanlış alarmı 30 -> 22;
    TEST 81/201 (tek modelle 85). Duyarlılık artmadığı için varsayılan tek model."""
    return KazaSinifAyarlari(pencere=1, esik=0.97, dogrulamasiz_esik=0.98)


@dataclass
class KazaSinifOlayi:
    t: float
    kutu: tuple
    puan: float
    arac_sayisi: int


def _merkez_boy(kutular: np.ndarray):
    k = np.asarray(kutular, float).reshape(-1, 4)
    return np.column_stack([(k[:, 0] + k[:, 2]) / 2, (k[:, 1] + k[:, 3]) / 2]), k[:, 3] - k[:, 1]


def durus_dogrulandi(gecmis, t0: float, kutu, t: float, a: KazaSinifAyarlari) -> bool:
    """
    gecmis: [(zaman, araç kutuları)] artan zaman sırasıyla, t anına kadar. t0 alarm anı, kutu alarm bölgesi.
    Bölgede şu an duran ve alarmdan önce orada olmayan bir araç varsa True.
    """
    if t - t0 < a.durma_s or not gecmis:
        return False
    simdi_m, simdi_b = _merkez_boy(gecmis[-1][1])
    x1, y1, x2, y2 = kutu
    icinde = (simdi_m[:, 0] >= x1) & (simdi_m[:, 0] <= x2) & (simdi_m[:, 1] >= y1) & (simdi_m[:, 1] <= y2)
    if not icinde.any():
        return False
    eski = [g for g in gecmis if t - a.durma_s - 0.6 <= g[0] <= t - a.durma_s]
    # durma süresi boyunca HER karede aynı yerde görülmeli: akan trafikte arka arkaya gelen
    # araçlar aynı noktadan geçer ama aralarındaki karelerde orası boştur
    aralik = [g for g in gecmis if t - a.durma_s <= g[0] <= t]
    once = min(gecmis, key=lambda g: abs(g[0] - (t0 - 1.0)))
    # video başında alarmdan 1 sn öncesi yoksa elde olan en eski kare kullanılır
    if not eski or (abs(once[0] - (t0 - 1.0)) > 0.6 and once is not gecmis[0]):
        return False
    once_m, _ = _merkez_boy(once[1])
    for m, b in zip(simdi_m[icinde], simdi_b[icinde]):
        yakin = lambda g: len(g[1]) and (np.linalg.norm(_merkez_boy(g[1])[0] - m, axis=1)   # noqa: E731
                                         < a.durma_tolerans * b).any()
        duruyor = any(yakin(g) for g in eski) and all(yakin(g) for g in aralik)
        yeni = not len(once_m) or (np.linalg.norm(once_m - m, axis=1) >= a.yeni_gelen_pay * b).all()
        if yeni and a.yeni_gelen_gecmis_s > 0:
            onceki = [g for g in gecmis if t0 - 1.0 - a.yeni_gelen_gecmis_s <= g[0] <= t0 - 0.5]
            orada = sum(1 for g in onceki if len(g[1]) and (np.linalg.norm(_merkez_boy(g[1])[0] - m, axis=1)
                                                             < a.yeni_gelen_pay * b).any())
            yeni = not onceki or orada < 0.5 * len(onceki)
        if duruyor and yeni:
            return True
    return False


class KazaSiniflandirici(BolgeIzleyici):
    girdi_sakla = False                 # eğitim için: son turun (bölge, hareket görüntüsü) çiftleri
    son_girdiler: list = []

    def __init__(self, model_yolu: str | list[str], cihaz: str = "cuda", ayarlar: KazaSinifAyarlari | None = None):
        """model_yolu liste ise olasılıkların ortalaması alınır (tek modele özgü yanılmalar elenir)."""
        from .cikarim import model_yukle
        yollar = [model_yolu] if isinstance(model_yolu, str) else list(model_yolu)
        self.modeller = [model_yukle(y) for y in yollar]
        self.kaza_no = [next(k for k, v in m.names.items() if v == "kaza") for m in self.modeller]
        self.cihaz = cihaz
        self.ayarlar = ayarlar or (topluluk_ayarlari() if len(yollar) > 1 else KazaSinifAyarlari())
        self._izlemeyi_kur()
        self._son_ham: list[tuple[tuple, float]] = []
        self._arac_gecmisi: deque = deque()          # (t, araç kutuları), son ~8 sn
        self._adaylar: list[KazaSinifOlayi] = []      # duruş doğrulaması bekleyen alarmlar

    def sahne_degisti(self):
        super().sahne_degisti()
        self._arac_gecmisi.clear()
        self._adaylar.clear()

    def guncelle(self, t: float, kare: np.ndarray, arac_kutulari: np.ndarray,
                 arac_guvenleri: np.ndarray | None = None) -> list[KazaSinifOlayi]:
        a = self.ayarlar
        self._son_ham = []           # ölçüm için: (bölge, bu turun olasılığı)
        gri = self._gri_ekle(t, kare)
        if gri is None:
            return []
        kutular = np.asarray(arac_kutulari, float).reshape(-1, 4)
        if arac_guvenleri is not None:
            kutular = kutular[np.asarray(arac_guvenleri, float).reshape(-1) >= a.min_guven]
        # duruş doğrulaması bekleyen alarmlar
        self._arac_gecmisi.append((t, kutular))
        while self._arac_gecmisi and t - self._arac_gecmisi[0][0] > a.dogrulama_s + 3.0:
            self._arac_gecmisi.popleft()
        dogrulanan = []
        for ol in list(self._adaylar):
            if durus_dogrulandi(list(self._arac_gecmisi), ol.t, ol.kutu, t, a):
                dogrulanan.append(ol)
                self._adaylar.remove(ol)
                self._olaylar.append((ol.t, _merkez_boy(np.array([ol.kutu]))[0][0]))
            elif t - ol.t > a.dogrulama_s:
                self._adaylar.remove(ol)
        if not len(kutular):
            return dogrulanan
        h, w = gri.shape
        bolgeler = []
        for k in arac_kumeleri(kutular):
            b = bolge_kutusu(kutular[k], BOLGE_KAT, h, w)
            if b[2] - b[0] >= max(16, a.min_boy_orani * min(h, w)):
                bolgeler.append((b, len(k)))
        bolgeler = sorted(bolgeler, key=lambda x: -(x[0][2] - x[0][0]))[:a.en_fazla_bolge]
        if not bolgeler:
            return dogrulanan
        g1, g2 = self._onceki_kareler(t)
        girdiler = []
        for (x1, y1, x2, y2), _ in bolgeler:
            girdiler.append(cv2.merge([cv2.resize(g[y1:y2, x1:x2], (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)
                                       for g in (g1, g2, gri)]))
        if self.girdi_sakla:
            self.son_girdiler = list(zip([b for b, _ in bolgeler], girdiler))
        if a.tta:
            girdiler = girdiler + [g[:, ::-1].copy() for g in girdiler]
        tum = [[float(r.probs.data[no]) for r in m.predict(girdiler, imgsz=BOYUT, device=self.cihaz,
                                                           half=(self.cihaz == "cuda"), verbose=False)]
               for m, no in zip(self.modeller, self.kaza_no)]
        olas = [sum(p) / len(p) for p in zip(*tum)]
        if a.tta:
            n_b = len(bolgeler)
            olas = [(olas[i] + olas[i + n_b]) / 2 for i in range(n_b)]
        yeni = []
        for (kutu, n), p in zip(bolgeler, olas):
            self._son_ham.append((kutu, p))
            b = self._bolge_bul(t, kutu, tek_kume=True)
            merkez, boy = b.merkez, b.boy
            b.olasiliklar.append(p)
            adet, ort = self._ortalama(b, kutu)
            if adet < a.pencere or ort < a.esik:
                continue
            if self._yakinda_yazildi(t, b):
                continue
            uzun = list(b.olasiliklar)[-a.dogrulamasiz_pencere:] if a.dogrulamasiz_pencere > 0 else []
            if (a.durus_dogrulama and uzun and len(uzun) == a.dogrulamasiz_pencere
                    and sum(uzun) / len(uzun) >= a.dogrulamasiz_esik):
                # çok emin: duruş beklenmez; aynı yerdeki bekleyen aday düşer
                self._adaylar = [x for x in self._adaylar
                                 if np.linalg.norm(_merkez_boy(np.array([x.kutu]))[0][0] - merkez) >= boy]
                self._olaylar.append((t, merkez))
                yeni.append(KazaSinifOlayi(t, kutu, sum(uzun) / len(uzun), n))
                continue
            if a.durus_dogrulama:
                # aynı yerde doğrulama bekleyen aday varsa yenisi açılmaz
                if not any(np.linalg.norm(_merkez_boy(np.array([x.kutu]))[0][0] - merkez) < boy for x in self._adaylar):
                    self._adaylar.append(KazaSinifOlayi(t, kutu, ort, n))
            else:
                self._olaylar.append((t, merkez))
                yeni.append(KazaSinifOlayi(t, kutu, ort, n))
        self._eskileri_at(t)
        return dogrulanan + yeni
