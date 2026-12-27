"""
İnsan kavgası tespiti (olay; ihlal değil). Yalnızca sabit kamerada.

Yöntem:
  1. Aday bölge: birbirine yakın en az iki kişi (kutu merkezleri arası < yakin_boy x boy). Kavga
     tek kişiyle olmaz; böylece kalabalık olmayan trafik sahnesinin büyük bölümü hiç taranmaz.
  2. Hareket görüntüsü: o bölgenin zaman aralıklı üç gri karesi üç renk kanalına konur
     (bkz. egitim/kavga_veri_hazirla.py). Hareketsiz yer gri, hareket eden yer renkli saçaklı olur.
  3. Sınıflandırma: YOLO26s-cls (kavga / normal), Surveillance Camera Fight Dataset (MIT lisanslı,
     300 güvenlik kamerası klibi) ile, sistemdeki gibi kesilmiş bölgelerle eğitildi. Kaynak videoya
     göre ayrılmış test bölümünde (80 video, eşikler doğrulama bölümünde seçildi) bütün sistemle video
     düzeyinde doğruluk %77,5: kesinlik %77, duyarlılık %81, normal videoların %26'sında yanlış alarm.
  4. Karar: aynı bölgenin son `pencere` sınıflandırmasının ortalaması eşiği geçerse olay yazılır.

İlk denenen iskelet (YOLO26s-pose) tabanlı kural aynı veride %63 doğrulukta kaldı: kavgada kişiler
üst üste bindiği için iskelet ve iz numaraları sık kopuyor.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .bolge_izleme import BolgeIzleyici

TUR = "kavga"


@dataclass
class KavgaAyarlari:
    min_kisi_guven: float = 0.25   # kişi kutusu güveni (kavgada kişiler üst üste biner, güven düşer)
    yakin_boy: float = 2.0         # iki kişinin merkezleri arası / ortalama boy
    bolge_kat: float = 1.6         # aday bölge, kişileri saran kutunun bu katı (kare)
    aralik_s: float = 0.16         # hareket görüntüsünün kanalları arası süre (eğitimdeki gibi)
    boyut: int = 256               # sınıflandırıcı girdi boyutu
    pencere: int = 4               # son kaç sınıflandırmanın ortalaması (~0,5 sn)
    esik: float = 0.6              # ortalama kavga olasılığı eşiği (doğrulama bölümünde seçildi)
    eslesme_boy: float = 1.0       # bölgenin bir sonraki karede aynı bölge sayılması için kayma sınırı
    tekrar_s: float = 10.0         # aynı yerde yeni olay en erken bu kadar sonra
    maske_pay: float = 0.1         # kişi kutuları bu kadar (boy) genişletilip dışı maskelenir
    max_grup_hizi: float = 0.6     # boy/sn; küme merkezi bundan hızlı gidiyorsa yürüyen gruptur
    grup_hiz_s: float = 0.8        # grup hızı bu süre üzerinden ölçülür
    arac_ortusme: float = 0.3      # kişinin kutusunun bu kadarı bir aracın üstündeyse sürücü/yolcudur
    # Uzaktaki küçük kişiler: hareket görüntüsü birkaç düzine pikselden büyütülür, sıkıştırma
    # gürültüsü hareket gibi görünür (Montreal'de durakta bekleyen yayalar kavga sanıldı).
    # Eğitim verisindeki kişiler karenin %25'inden büyük.
    min_kisi_orani: float = 0.08   # kişi boyu / kare yüksekliği
    # Kamera sallanıyorsa (elde çekim, rüzgârda direk) her yer hareketli görünür: karenin ortanca
    # değişimi bu kadar gri seviyeyi aşarsa o tur kavga olasılığı sayılmaz.
    max_kamera_degisimi: float = 6.0
    # Görünüm modeli (tek renkli kare: duruş/temas; egitim/kavga_gorunum_hazirla.py) verilmişse
    # olasılık = min(hareket, görünüm): iki model de kavga demeli. Doğrulamada (46 video + 19 trafik)
    # ortalama birleşim hiçbir eşikte hareket modelinden iyi olmadı; "ikisi de" birleşimi yanlış alarmı azalttı.
    # 24.11: iki model RWF-2000 eğitim bölümüyle yeniden eğitildi; duyarlılık öncelikli eşik 0,6.
    # Test (ayarda kullanılmadı): gözetim 28/42 kavga, 7/38 normalde alarm; RWF-2000 doğrulama 146/200,
    # 13/200 normalde alarm; 19 trafik videosunda 0 alarm (egitim/kavga_birlesim_olc.py).
    esik_gorunumlu: float = 0.6
    suzgec_gorunumlu: bool = False   # görünüm modeli varken de süzgeçleri uygula


@dataclass
class KavgaOlayi:
    t: float
    kutu: tuple
    puan: float           # pencere ortalaması (kavga olasılığı)
    kisi_sayisi: int


def kume_bul(kutular: np.ndarray, yakin_boy: float, en_az: int = 2) -> list[list[int]]:
    """Birbirine yakın kutuları kümeler (birleşim-bul); en az `en_az` üyeli kümeleri döndürür."""
    n = len(kutular)
    ata = list(range(n))

    def bul(i):
        while ata[i] != i:
            ata[i] = ata[ata[i]]
            i = ata[i]
        return i

    merkez = np.column_stack([(kutular[:, 0] + kutular[:, 2]) / 2, (kutular[:, 1] + kutular[:, 3]) / 2])
    boy = kutular[:, 3] - kutular[:, 1]
    for i in range(n):
        for j in range(i + 1, n):
            # boyları çok farklı iki kişi (biri uzakta) yan yana görünse de yakın değildir
            if max(boy[i], boy[j]) > 2.0 * min(boy[i], boy[j]):
                continue
            if np.linalg.norm(merkez[i] - merkez[j]) < yakin_boy * (boy[i] + boy[j]) / 2:
                ata[bul(i)] = bul(j)
    kumeler: dict[int, list[int]] = {}
    for i in range(n):
        kumeler.setdefault(bul(i), []).append(i)
    return [k for k in kumeler.values() if len(k) >= en_az]


def maskeli_girdi(griler, kutular: np.ndarray, bolge, boyut: int, pay: float) -> np.ndarray:
    """
    Bölgenin üç gri karesinden hareket görüntüsü; kişi kutuları dışı sabit griyle örtülür.
    Arka planda geçen araç, ağaç ya da başka kalabalığın hareketi kavga sanılmasın diye
    sınıflandırıcı yalnızca kümedeki kişilerin hareketini görür.
    """
    bx1, by1, bx2, by2 = bolge
    m = np.zeros((by2 - by1, bx2 - bx1), np.uint8)
    for x1, y1, x2, y2 in kutular:
        p = pay * (y2 - y1)
        m[max(0, int(y1 - p - by1)):max(0, int(y2 + p - by1)), max(0, int(x1 - p - bx1)):max(0, int(x2 + p - bx1))] = 1
    kanallar = []
    for g in griler:
        k = g[by1:by2, bx1:bx2].copy()
        k[m == 0] = 128
        kanallar.append(cv2.resize(k, (boyut, boyut), interpolation=cv2.INTER_AREA))
    return cv2.merge(kanallar)


def surucu_mu(kisi: np.ndarray, araclar: np.ndarray, oran: float) -> bool:
    """Kişi kutusunun büyük kısmı bir aracın üstündeyse (motosiklet/bisiklet sürücüsü, yolcu)."""
    if len(araclar) == 0:
        return False
    alan = max((kisi[2] - kisi[0]) * (kisi[3] - kisi[1]), 1.0)
    gen = np.clip(np.minimum(araclar[:, 2], kisi[2]) - np.maximum(araclar[:, 0], kisi[0]), 0, None)
    yuk = np.clip(np.minimum(araclar[:, 3], kisi[3]) - np.maximum(araclar[:, 1], kisi[1]), 0, None)
    return bool((gen * yuk / alan).max() >= oran)


def bolge_kutusu(kutular: np.ndarray, kat: float, h: int, w: int) -> tuple[int, int, int, int]:
    x1, y1 = kutular[:, 0].min(), kutular[:, 1].min()
    x2, y2 = kutular[:, 2].max(), kutular[:, 3].max()
    kenar = max(x2 - x1, y2 - y1) * kat
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    kenar = min(kenar, h, w)
    bx1 = int(np.clip(cx - kenar / 2, 0, w - kenar))
    by1 = int(np.clip(cy - kenar / 2, 0, h - kenar))
    return bx1, by1, int(bx1 + kenar), int(by1 + kenar)


class KavgaDenetimi(BolgeIzleyici):
    gorunum = None          # görünüm modeli (isteğe bağlı)
    kayit: list | None = None

    def __init__(self, model_yolu: str, cihaz: str = "cuda", ayarlar: KavgaAyarlari | None = None,
                 gorunum_yolu: str | None = None):
        from .cikarim import model_yukle
        self.model = model_yukle(model_yolu)
        self.kavga_no = next(k for k, v in self.model.names.items() if v == "kavga")
        self.gorunum = model_yukle(gorunum_yolu) if gorunum_yolu else None
        self.kayit: list | None = None      # ölçüm için: (t, bölge kimliği, hareket p, görünüm p, süzgeç)
        self.cihaz = cihaz
        self.ayarlar = ayarlar or KavgaAyarlari()
        self._izlemeyi_kur()

    @staticmethod
    def kisileri_bul(model, kare: np.ndarray, cihaz: str = "cuda"):
        """COCO YOLO26s ile kişiler ve araçlar. Döner: (kare, ölçek, kişi kutuları, güvenleri, araç kutuları).

        Kare en çok 1920 px'e küçültülür, model 640 girdiyle çalışır; kutular küçültülmüş karededir.
        Ölçüm (27.12): 1280 girdide RWF-2000'de 166/200 yerine 141/200 kavga bulundu. Eğitim bölgeleri de
        640 ile çıkarıldı; egitim/kavga_birlesim_olc.py aynı işlevi kullanır."""
        o = min(1.0, 1920 / max(kare.shape[:2]))
        if o < 1:
            kare = cv2.resize(kare, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
        k = model.predict(kare, classes=[0, 1, 2, 3, 5, 7], conf=0.15, imgsz=640, device=cihaz,
                          half=(cihaz == "cuda"), verbose=False)[0].boxes
        insan = k.cls.cpu().numpy().astype(int) == 0
        xyxy, guven = k.xyxy.cpu().numpy(), k.conf.cpu().numpy()
        return kare, o, xyxy[insan], guven[insan], xyxy[~insan & (guven >= 0.3)]

    def guncelle(self, t: float, kare: np.ndarray, insan_kutulari: np.ndarray,
                 insan_guvenleri: np.ndarray, arac_kutulari: np.ndarray | None = None) -> list[KavgaOlayi]:
        a = self.ayarlar
        gri = self._gri_ekle(t, kare)
        if gri is None:
            return []
        kutular = np.asarray(insan_kutulari, float).reshape(-1, 4)
        kutular = kutular[np.asarray(insan_guvenleri, float).reshape(-1) >= a.min_kisi_guven]
        kutular = kutular[(kutular[:, 3] - kutular[:, 1]) >= a.min_kisi_orani * gri.shape[0]]
        if arac_kutulari is not None and len(kutular):
            araclar = np.asarray(arac_kutulari, float).reshape(-1, 4)
            kutular = np.array([k for k in kutular if not surucu_mu(k, araclar, a.arac_ortusme)]).reshape(-1, 4)
        kumeler = kume_bul(kutular, a.yakin_boy) if len(kutular) >= 2 else []
        if not kumeler:
            return []
        h, w = gri.shape
        g1, g2 = self._onceki_kareler(t)
        # Kamera sallanması yalnızca arka plandan ölçülür: kişilerin (ve araçların) kendi hareketi,
        # özellikle kişiler kareyi dolduruyorsa, ortancayı yükseltip gerçek kavgayı eliyordu.
        fark = cv2.absdiff(g1[::4, ::4], gri[::4, ::4])
        arka = np.ones(fark.shape, bool)
        for x1, y1, x2, y2 in np.vstack([np.asarray(insan_kutulari, float).reshape(-1, 4),
                                         np.asarray(arac_kutulari if arac_kutulari is not None else [],
                                                    float).reshape(-1, 4)]):
            arka[max(0, int(y1) // 4):int(y2) // 4 + 1, max(0, int(x1) // 4):int(x2) // 4 + 1] = False
        kamera_oynak = (arka.mean() > 0.2
                        and float(np.median(fark[arka])) > a.max_kamera_degisimi)
        girdiler, bolge_kutulari, kisi_sayilari, kisi_merkezi, kisi_boyu = [], [], [], [], []
        for k in kumeler:
            bolge = bolge_kutusu(kutular[k], a.bolge_kat, h, w)
            if bolge[2] - bolge[0] < 16:
                continue
            girdiler.append(maskeli_girdi((g1, g2, gri), kutular[k], bolge, a.boyut, a.maske_pay))
            bolge_kutulari.append(bolge)
            kisi_sayilari.append(len(k))
            kk = kutular[k]
            kisi_merkezi.append(np.array([(kk[:, 0] + kk[:, 2]).mean() / 2, (kk[:, 1] + kk[:, 3]).mean() / 2]))
            kisi_boyu.append(float((kk[:, 3] - kk[:, 1]).mean()))
        if not girdiler:
            return []
        sonuc = self.model.predict(girdiler, imgsz=a.boyut, device=self.cihaz,
                                   half=(self.cihaz == "cuda"), verbose=False)
        pg = [0.0] * len(sonuc)
        if self.gorunum is not None:
            renkli = [cv2.resize(kare[y1:y2, x1:x2], (a.boyut, a.boyut), interpolation=cv2.INTER_AREA)
                      for x1, y1, x2, y2 in bolge_kutulari]
            gs = self.gorunum.predict(renkli, imgsz=a.boyut, device=self.cihaz,
                                      half=(self.cihaz == "cuda"), verbose=False)
            gno = next(k for k, v in self.gorunum.names.items() if v == "kavga")
            pg = [float(r.probs.data[gno]) for r in gs]
        yeni = []
        for kutu, n, r, km, kb, p_g in zip(bolge_kutulari, kisi_sayilari, sonuc, kisi_merkezi, kisi_boyu, pg):
            p_h = float(r.probs.data[self.kavga_no])
            p = min(p_h, p_g) if self.gorunum is not None else p_h
            suzgec = False
            b = self._bolge_bul(t, kutu, tek_kume=False)
            b.kisi_merkezleri.append((t, km, kb))
            # Süzgeçler (kamera sallanması, yürüyen grup) yalnız hareket modeli varken uygulanır. Görünüm
            # modeliyle (24.11) trafik videolarında süzgeçsiz de yanlış alarm çıkmadı (0/19), süzgeçler ise
            # gerçek kavgaların bir kısmını eliyordu: doğrulamada 17 -> 20/24 bulundu (normalde alarm 6 -> 8/22).
            suz_acik = self.gorunum is None or a.suzgec_gorunumlu
            if kamera_oynak:
                p, suzgec = (0.0 if suz_acik else p), True
            # Birlikte yürüyen grup (karşıya geçen yayalar) kavga değildir: kavgada kişiler aynı
            # yerde kalır. Grup hızlı ilerliyorsa bu tur kavga olasılığı sayılmaz.
            eski = next((x for x in b.kisi_merkezleri if x[0] >= t - a.grup_hiz_s - 1e-6), None)
            if eski is not None and t - eski[0] >= a.grup_hiz_s * 0.6:
                hiz = np.linalg.norm(km - eski[1]) / max(kb, 1.0) / (t - eski[0])
                if hiz > a.max_grup_hizi:
                    p, suzgec = (0.0 if suz_acik else p), True
            if self.kayit is not None:
                self.kayit.append((t, id(b), p_h, p_g, suzgec))
            b.olasiliklar.append(p)
            adet, ort = self._ortalama(b, kutu)
            if adet < a.pencere or ort < (a.esik_gorunumlu if self.gorunum is not None else a.esik):
                continue
            if self._yakinda_yazildi(t, b):
                continue
            self._olaylar.append((t, b.merkez))
            yeni.append(KavgaOlayi(t, kutu, ort, n))
        self._eskileri_at(t)
        return yeni
