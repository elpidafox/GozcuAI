"""
Trafik ihlali tespiti — ana giriş noktası.

Akış (her kare için):
  1. Kamera hareketi dengeleyici: kare -> referans kare dönüşümü
  2. YOLO: araç tespiti
  3. Tespitler referans koordinatlarına taşınır ve takip edilir
     (her araca kalıcı bir ID; bkz. ihlal/takipci.py)
  4. İhlal motoru kuralları değerlendirir. Kural kaynakları:
       - öğrenilmiş trafik akışı (ters yön, varsayılan açık)
       - sahne segmentasyon modeli (--sahne-modeli; emniyet şeridi, refüj, yaya geçidi)
       - elle çizilmiş bölgeler (--bolgeler; test ve gösterim için)
  5. İhlaller CSV'ye ve kanıt fotoğrafı olarak kaydedilir

Kullanım:
    python calistir.py --kaynak video.mp4
    python calistir.py --kaynak video.mp4 --sabit --video
    python calistir.py --kaynak veri/kareler --baslangic 1214.jpg --bitis 1300.jpg
    python calistir.py --kaynak veri/kareler --bolgeler bolgeler/otoyol.json --bitis 1300.jpg
"""

import argparse
import csv
import datetime as dt
import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ihlal import Dengeleyici, IhlalMotoru, Iz, bolgeleri_yukle, donustur, olcek
from ihlal.kurallar import Ihlal
from ihlal.akis import AkisHaritasi
from ihlal.arka_plan import ArkaPlanYazici, onden_getir
from ihlal.cizim import (ETIKETLER, INSAN_RENGI, akis_ciz, araclari_ciz, bolgeleri_ciz, isik_ciz,
                         kavga_ciz, panel_ciz, serit_ciz)
from ihlal.delil import delil_bilgisi
from ihlal.goruntu import yaz
from ihlal.hazirlik import model_yolu, sahne_modelleri
from ihlal.birlesik import ORTAK_SINIFLAR, birlestir
from ihlal.dilimli import dilimli_tespit
from ihlal.kaynak import KareKaynagi, kucuk_gri, sahne_kesildi
from ihlal.serit import SeritIzleyici
from ihlal.takipci import Takipci

# Model sınıf adı -> "arac" / "insan". Yalnızca bu iki sınıf ayırt edilir.
# Adla eşlendiği için hem COCO hem VisDrone ile eğitilmiş modeller çalışır.
SINIF_ESLEME = {
    "car": "arac", "van": "arac", "truck": "arac", "bus": "arac",
    "motorcycle": "arac", "motor": "arac", "arac": "arac",
    "person": "insan", "pedestrian": "insan", "people": "insan", "insan": "insan", "human": "insan",
    "tasit": "arac",
}
SINIFLAR = ("arac", "insan")
# Kutusu görüntü kenarına bu kadar yakın nesne "kısmen görünür" sayılır
KENAR_PAYI_PX = 4
# Kamera hareketi art arda bu kadar karede kestirilemezse sahne değişmiş sayılır
SAHNE_KESME_KARE = 2


def sinif_esle(model_adlari: dict) -> dict[int, str]:
    """Model sınıf ID'si -> 'arac' / 'insan'. Diğer sınıflar tespit edilmez."""
    siniflar = {int(i): SINIF_ESLEME[str(ad).lower()] for i, ad in model_adlari.items()
                if str(ad).lower() in SINIF_ESLEME}
    if "arac" not in siniflar.values():
        raise SystemExit(f"[HATA] Modelde araç sınıfı yok. Model sınıfları: {model_adlari}")
    return siniflar


class BoyutFiltresi:
    """
    Sahnedeki tipik nesne boyundan çok küçük kutuları eler (sınıf başına ayrı).
    Örnek veride çimdeki/çatıdaki küçük nesneler (~15-25 px) araç sanıldı;
    gerçek araçlar ~100 px. Tipik boy, güvenilir (>= 0,5) tespitlerin son
    50 boyunun medyanıdır; yeterli örnek yoksa filtre uygulanmaz.
    """

    def __init__(self, min_oran: float = 0.4, guvenilir: float = 0.5, ornek: int = 50):
        from collections import deque
        self.min_oran, self.guvenilir = min_oran, guvenilir
        self._boylar = {s: deque(maxlen=ornek) for s in SINIFLAR}

    def tipik(self, sinif: str) -> float | None:
        b = self._boylar[sinif]
        return float(np.median(b)) if len(b) >= 5 else None

    def gecenler(self, boylar, siniflar, guvenler) -> np.ndarray:
        for b, s, g in zip(boylar, siniflar, guvenler):
            if g >= self.guvenilir:
                self._boylar[s].append(float(b))
        maske = np.ones(len(boylar), bool)
        for i, (b, s) in enumerate(zip(boylar, siniflar)):
            tipik = self.tipik(s)
            if tipik is not None and b < self.min_oran * tipik:
                maske[i] = False
        return maske


def izleri_cikar(sonuc, M: np.ndarray, takipciler: dict[str, Takipci], siniflar: dict[int, str],
                 boyut: BoyutFiltresi | None = None,
                 sinif_esikleri: dict[str, float] | None = None) -> dict[str, list[Iz]]:
    """
    Tespitleri referans koordinatlarına taşır, sınıf başına ayrı takipçiden
    geçirir. Döndürür: {'arac': [Iz...], 'insan': [Iz...]} (yalnızca onaylı izler).
    """
    sonuclar = {s: [] for s in takipciler}
    kutular = sonuc.boxes
    if kutular is None or len(kutular) == 0:
        for tk in takipciler.values():
            tk.guncelle(np.empty((0, 2)), [], [])
        return sonuclar
    xyxy = kutular.xyxy.cpu().numpy()
    guvenler = kutular.conf.cpu().numpy()
    adlar = np.array([siniflar.get(int(c), "") for c in kutular.cls.cpu().numpy()])
    piksel_boy = np.hypot(xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1])

    gecen = boyut.gecenler(piksel_boy, adlar, guvenler) if boyut else np.ones(len(xyxy), bool)
    for sinif, esik in (sinif_esikleri or {}).items():   # ör. insan: düşük güvenli kutuları at
        gecen &= (adlar != sinif) | (guvenler >= esik)
    merkezler = np.column_stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2])
    merkezler_ref = donustur(M, merkezler)
    boylar = piksel_boy * olcek(M)
    h, w = sonuc.orig_shape
    k = KENAR_PAYI_PX
    kenarda = (xyxy[:, 0] < k) | (xyxy[:, 1] < k) | (xyxy[:, 2] > w - k) | (xyxy[:, 3] > h - k)

    for sinif, tk in takipciler.items():
        idx = np.where((adlar == sinif) & gecen)[0]
        for iz_id, j, _ in tk.guncelle(merkezler_ref[idx], boylar[idx], adlar[idx], guvenler[idx]):
            d = idx[j]
            m = merkezler_ref[d]
            sonuclar[sinif].append(Iz(iz_id, tuple(float(v) for v in xyxy[d]),
                                      (float(m[0]), float(m[1])), float(boylar[d]), sinif,
                                      bool(kenarda[d]), float(guvenler[d])))
    return sonuclar


def hareket_durumlari(motor: IhlalMotoru, izler: list[Iz], t: float) -> dict[int, str]:
    """
    Ekran etiketi için hareket durumu (ASCII; cv2.putText Türkçe karakter basamaz).
    Eşikler ihlal kurallarıyla aynıdır: >= hareketli_esik 'Hareketli',
    <= duran_esik 'Hareketsiz', arası 'Yavas'. Hız henüz ölçülemediyse veya araç
    kısmen görünüyorsa durum yazılmaz.
    """
    a = motor.ayarlar
    durumlar = {}
    for iz in izler:
        if iz.kenarda:
            continue
        h = motor.hiz(iz.iz_id, t)
        if h is None:
            continue
        if h[0] >= a.hareketli_esik:
            durumlar[iz.iz_id] = "Hareketli"
        elif h[0] <= a.duran_esik:
            durumlar[iz.iz_id] = "Hareketsiz"
        else:
            durumlar[iz.iz_id] = "Yavas"
    return durumlar


PLAKA_FOTO_TURLERI = ("kaza", "kirmizi_isik")


def olay_adi(ih, kare_adi: str, kullanilan: set[str]) -> str:
    """Kanıt dosyalarının ortak kökü (kanıt fotoğrafı, klip, plaka fotoğrafı). Aynı karede iki ayrı kaza
    bulunursa ikincinin dosyaları birincinin üstüne yazılmasın diye sonuna _2 eklenir."""
    kok = f"{ih.tur}_{ih.bolge.replace(':', '-')}_id{ih.iz_id}_{os.path.splitext(kare_adi)[0]}"
    ad, n = kok, 1
    while ad in kullanilan:
        n += 1
        ad = f"{kok}_{n}"
    kullanilan.add(ad)
    return ad


def yakinda_kaza(kazalar: list, t: float, kutu, sure: float, pay_x: float, pay_y: float) -> bool:
    """Bu bölgede (kutu boyunun pay katı çevresinde) son `sure` saniyede kaza yazıldı mı."""
    mx, my = (kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2
    px, py = pay_x * (kutu[2] - kutu[0]), pay_y * (kutu[3] - kutu[1])
    return any(t - t0 < sure and k[0] - px <= mx <= k[2] + px and k[1] - py <= my <= k[3] + py
               for t0, k in kazalar)


def canli_goruntu_yaz(yol: str, kare) -> None:
    """Arayüzdeki canlı görüntü. Yarım dosya okunmasın diye önce yanına yazılır, sonra yerine konur."""
    gecici = yol + ".tmp.jpg"
    yaz(gecici, kare, 80)
    try:
        os.replace(gecici, yol)
    except OSError:        # sunucu o anda dosyayı okuyor: bir sonraki kare yazılır
        pass


def kullanilan_ayarlar(a, islem_fps: float, **acik) -> list[tuple[str, str]]:
    """Rapora yazılan ayarlar: aynı videoyla aynı sonuç yeniden elde edilebilsin."""
    l = [("Kamera", "Sabit" if a.sabit else "Drone"), ("İşlenen kare", f"saniyede {islem_fps:.2f}"),
         ("Tespit girdisi", f"{a.imgsz} px" + (f", dilim {a.dilim} px, dilim girdisi {a.dilim_imgsz} px" if a.dilim else "")),
         ("Güven eşiği", f"araç {a.conf}, insan {a.insan_conf}")]
    if a.sabit:
        l.append(("Plaka biçimi", {"TR": "Türkiye"}.get(a.plaka_bicimi, "Tüm ülkeler")))
        l += [(ad, "Açık" if x else "Kapalı") for ad, x in acik.items()]
    if a.kirmizi_say:
        l.append(("Benzetim", f"{a.kirmizi_say} s aralığında ışık kırmızı sayıldı"))
    return l


def secenekler() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Drone / sabit kamera trafik ihlali tespiti")
    p.add_argument("--kaynak", "--kareler", dest="kaynak", required=True,
                   help="Video dosyası (.mp4 ...) veya görüntü klasörü")
    p.add_argument("--video-adi", default=None, help="Rapora yazılacak dosya adı (varsayılan: kaynağın adı)")
    p.add_argument("--baslangic", default=None,
                   help="Klasörde ilk kare adı, videoda saniye. Bölge dosyası verildiyse "
                        "varsayılan onun referans_kare'si")
    p.add_argument("--bitis", default=None, help="Klasörde son kare adı, videoda saniye")
    p.add_argument("--fps", type=float, default=None,
                   help="Klasör için kare hızı (varsayılan 7,5). Videoda kendi FPS'i kullanılır")
    p.add_argument("--atla", type=int, default=None,
                   help="Her N. kareyi işle. Videoda varsayılan: ~7,5 FPS'e indirecek değer")
    p.add_argument("--model", "--tespit-modeli", dest="model", default=None,
                   help="Araç/insan tespit modeli. Varsayılan: modeller/arac.pt varsa o "
                        "(VisDrone ile eğitilmiş YOLO26), yoksa yolo26s.pt (COCO)")
    p.add_argument("--ek-model", default=None,
                   help="Sonuçları birleştirilecek ikinci tespit modeli. Varsayılan: --sabit ile "
                        "MOBESE modeli seçildiyse yolo26s.pt (yer seviyesindeki kamerada yakın "
                        "araçlar için); kapatmak için 'yok'")
    p.add_argument("--sahne-modeli", nargs="+", default=None,
                   help="Sahne segmentasyon model(ler)i (.pt). Verilmezse kamera türüne göre modeller/ "
                        "klasöründen seçilir (sabit: yaya_gecidi.pt; drone: yaya_gecidi_drone.pt, "
                        "refuj.pt, yol.pt). Çakışmada önce yazılan öncelikli")
    p.add_argument("--sahne-kapali", action="store_true",
                   help="Sahne modellerini kullanma (yaya geçidi kuralları çalışmaz)")
    p.add_argument("--sahne-araligi", type=int, default=5, help="Segmentasyon kaç karede bir çalışsın")
    p.add_argument("--dilim", type=int, default=None,
                   help="SAHI dilimli tespit: dilim boyutu px (0: kapalı). Verilmezse drone'da 640, sabit "
                        "kamerada kapalı. Küçük nesnelerde "
                        "mAP50'yi artırır (VisDrone'da +3,4 puan), ama tespit ~3 kat yavaşlar")
    p.add_argument("--dilim-imgsz", type=int, default=960, help="Her dilimin modele verildiği boyut")
    p.add_argument("--bolgeler", default=None, help="Elle çizilmiş bölge dosyası (.json), isteğe bağlı")
    p.add_argument("--sabit", action="store_true",
                   help="Sabit kamera (MOBESE): görüntü dengeleme yapılmaz, kare = yer koordinatı. "
                        "Eğik bakışta dengeleyicinin benzerlik dönüşümü perspektifi karşılayamaz")
    p.add_argument("--kaza-sinif-kapali", action="store_true",
                   help="Sabit kamerada kaza sınıflandırıcısını kapat (modeller/kaza.pt; yalnızca kural kalır). "
                        "Açıkken kazasız trafikte dakikada ~1,4 yanlış alarm (duran araç kuralıyla ~1,8), bkz. ihlal/kaza_siniflandirici.py")
    p.add_argument("--klip-kapali", action="store_true",
                   help="Kaza ve kavga olaylarında kanıt klibi (olaydan 3 sn önce - 3 sn sonra, cikti/klip/) yazma")
    p.add_argument("--plaka-goruntu-kapali", action="store_true",
                   help="Kaza ve kırmızı ışık olaylarında araç ve plaka fotoğrafı (cikti/plaka/, plakalar.csv) alma")
    p.add_argument("--arayuz", action="store_true",
                   help="Web arayüzü verisi: çizimsiz video (temiz.mp4), araç konumları ve plakaları (araclar.json)")
    p.add_argument("--arac-kaydi-kapali", action="store_true",
                   help="Sabit kamerada bütün araçların plakasını okuma (araclar.csv yazılmaz; ihlal ve "
                        "olaylardaki araçların plakası yine okunur)")
    p.add_argument("--duran-arac-kapali", action="store_true",
                   help="Sabit kamerada 'akan trafikte duran araç' kaza belirtisini kapat (ihlal/kaza_duran.py)")
    p.add_argument("--kavga-kapali", action="store_true",
                   help="Sabit kamerada kavga tespitini kapat (modeller/kavga.pt)")
    p.add_argument("--isik-kapali", action="store_true",
                   help="Sabit kamerada kırmızı ışık ihlalini kapat (lambalar COCO modeliyle bulunur)")
    p.add_argument("--kirmizi-say", default=None, metavar="BAS-BIT[,BAS-BIT]",
                   help="BENZETİM: bu saniye aralıklarında ışık lambadan bağımsız kırmızı sayılır. "
                        "Gerçek ihlal içeren video yokken kural zincirini gerçek görüntüde sınamak içindir; "
                        "ihlaller 'isik-benzetim' kaynağıyla yazılır")
    p.add_argument("--plaka-bicimi", choices=["TR"], default=None,
                   help="Sabit kamerada plaka okuması bu ülkenin plaka biçimine uydurulur (TR: il "
                        "kodu + 1-3 harf + 2-4 rakam; I/1, B/8 gibi karışıklıklar düzeltilir, "
                        "biçime uymayan okuma atılır). Verilmezse biçim denetlenmez")
    p.add_argument("--akis-kapali", action="store_true",
                   help="Trafikten öğrenilen ters yön tespitini kapat (--sabit'te zaten kapalı)")
    p.add_argument("--serit-kapali", action="store_true",
                   help="Sürekli çizgi (şerit ihlali) tespitini kapat")
    p.add_argument("--serit-surekli-boy", type=float, default=None,
                   help="Bu kadar araç boyundan uzun çizgi sürekli sayılır (vars. 2,5). "
                        "Doğrulama için küçük verilirse (ör. 0,3) kesikli çizgiler de sürekli "
                        "sayılır ve her şerit değişimi yakalanır — SİMÜLASYON")
    p.add_argument("--conf", type=float, default=0.15,
                   help="Tespit güven eşiği; düşük tutulur, yanlış tespitleri takipçi eler")
    p.add_argument("--insan-conf", type=float, default=0.75,
                   help="İnsan için en düşük güven (vars. 0,75); altındakiler insan sayılmaz")
    p.add_argument("--imgsz", type=int, default=1280,
                   help="Model girdi boyutu; havadan küçük araçlar için 1280 önerilir")
    p.add_argument("--cihaz", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--cikti", default="cikti", help="Çıktı klasörü")
    p.add_argument("--goster", action="store_true", help="Canlı pencere aç ('q' ile çık)")
    p.add_argument("--video", action="store_true", help="İşaretli videoyu kaydet (sonuc.mp4)")
    p.add_argument("--video-genislik", type=int, default=1920,
                   help="sonuc.mp4 en çok bu genişlikte yazılır (4K/8K kaynak küçültülür; 0: özgün boyut). "
                        "Kanıt görüntüleri her zaman tam boydur")
    return p.parse_args()


def varsayilanlari_tamamla(a) -> None:
    """Verilmeyen seçenekleri kamera türüne göre doldurur: sahne modelleri ve dilimli tespit."""
    if a.sahne_kapali:
        a.sahne_modeli = None
    elif a.sahne_modeli is None:
        a.sahne_modeli = sahne_modelleri(a.sabit) or None
    if a.dilim is None:
        a.dilim = 0 if a.sabit else 640


def main():
    a = secenekler()
    varsayilanlari_tamamla(a)
    video_adi = a.video_adi or os.path.basename(os.path.normpath(a.kaynak))

    from ihlal.cikarim import model_yukle   # ağır import; --help hızlı açılsın diye burada

    referans, bolgeler = bolgeleri_yukle(a.bolgeler) if a.bolgeler else (None, [])
    baslangic = a.baslangic or referans
    atla = a.atla
    kaynak = KareKaynagi(a.kaynak, fps=a.fps, baslangic=baslangic, bitis=a.bitis, atla=1)
    if atla is None:
        atla = max(1, round(kaynak.fps / 7.5)) if kaynak.video else 1
    kaynak.atla = atla
    islem_fps = kaynak.fps / atla
    if bolgeler and referans and baslangic != referans:
        print(f"[UYARI] Bölgeler '{referans}' karesine göre çizilmiş ama işlem '{baslangic}' "
              f"karesinden başlıyor; bölgeler kayık görünebilir.")

    coco = model_yolu("yolo26s.pt") or "yolo26s.pt"
    if a.model is None:
        # Proje genelinde YOLO26 kullanılır: VisDrone ile eğitilmiş model hazırsa o,
        # değilse hazır COCO YOLO26s.
        # Sabit kamerada MOBESE açısına ince ayarlı model (UA-DETRAC) varsa o kullanılır.
        a.model = model_yolu("arac.pt") or coco
        if a.sabit and model_yolu("arac_mobese.pt"):
            a.model = model_yolu("arac_mobese.pt")
            a.ek_model = a.ek_model or coco
    model = model_yukle(a.model)
    siniflar = sinif_esle(model.names)
    # (model, o modelin sınıf haritası). Birden çok model varsa sonuçlar birleştirilir
    # ve sınıf numaraları ortaklaşır (ihlal/birlesik.py).
    tespit_modelleri = [(model, siniflar)]
    if a.ek_model and a.ek_model.lower() != "yok":
        ek = model_yukle(a.ek_model)
        # Ek modelden yalnızca araçlar alınır; insan tespiti ana modelde kalır
        # (yaya kuralı ana modelin tespitleriyle doğrulandı).
        tespit_modelleri.append((ek, {i: s for i, s in sinif_esle(ek.names).items() if s == "arac"}))
        siniflar = dict(ORTAK_SINIFLAR)
    # Lambaları (kırmızı ışık) ve kavga için kişileri de COCO modeli bulur; ek model oysa ikinci kez yüklenmez
    ek_coco = len(tespit_modelleri) > 1 and os.path.basename(str(a.ek_model)).lower() == "yolo26s.pt"
    sahne = None
    if a.sahne_modeli:
        from ihlal.sahne import CokluSahne, SahneModeli
        # Eğik bakışta zebra çubuklarının aralığı perspektifle değişir, desen doğrulaması
        # geçidin yalnızca bir parçasını kabul eder; sabit kamerada model alanı doğrudan
        # kullanılır (yaya_gecidi.pt yerden çekilmiş görüntülerle eğitildi, mAP50 %95,8)
        modeller = [SahneModeli(m, cihaz=a.cihaz, aralik=a.sahne_araligi, zebra_dogrula=not a.sabit,
                                sabit=a.sabit)
                    for m in a.sahne_modeli]
        sahne = modeller[0] if len(modeller) == 1 else CokluSahne(modeller)
    # Sabit kamera yerden/yatık bakar: karşılıklı şeritler görüntüde üst üste biner, akış
    # haritası yönleri ayıramaz (Gaithersburg videosunda 2 yanlış ters yön) -> kapalı
    akis = None if (a.akis_kapali or a.sabit) else AkisHaritasi()
    serit = None
    if not a.serit_kapali:
        from ihlal.serit import SeritAyarlari
        serit_ayar = SeritAyarlari()
        if a.serit_surekli_boy is not None:
            serit_ayar.surekli_boy = a.serit_surekli_boy
            print(f"[UYARI] Sürekli çizgi eşiği {a.serit_surekli_boy} araç boyu "
                  f"(varsayılan 2,5) — kesikli çizgiler de sürekli sayılabilir")
        serit = SeritIzleyici(serit_ayar)

    dengeleyici = Dengeleyici()
    boyut = BoyutFiltresi()
    takipciler = {s: Takipci() for s in dict.fromkeys(siniflar.values())}
    motor = IhlalMotoru(bolgeler, akis=akis, sahne=sahne, serit=serit)
    motor.ayarlar.park_hareket_sart = a.sabit   # sabit kamerada: gelip durduğu görülen araç
    # İnsanlar araç kurallarına girmez (yayalar her yöne yürüyebilir); ayrı, kuralsız
    # bir motor yalnızca hareket durumlarını (hız geçmişi) hesaplar.
    motor_insan = IhlalMotoru()
    # Yaya geçidi dışından geçen yaya: yalnızca sabit kamerada (drone'da yayalar
    # çok küçük, ayak noktası güvenilmez). Yol, araçların üzerinden geçtiği yerdir.
    yaya = duragan = None
    if a.sabit and "insan" in siniflar.values():
        from ihlal.yaya import YayaDenetimi
        yaya = YayaDenetimi(sahne)
        for m in (modeller if a.sahne_modeli else []):
            # Yoldan uzaktaki yanlış geçit alanları atılır (tek araç geçen hücre + %8 pay, yukarı %2:
            # yolun üstündeki bina cephesi geçit sanılıyordu, E18)
            m.yol_maskesi = lambda h, w, o: yaya.yol.maske(h, w, o, min_arac=1, genislet=0.08,
                                                           genislet_yukari=0.02)
        from ihlal.duragan import DuraganSuzgec
        duragan = DuraganSuzgec(lambda: yaya.yol)
        if serit is not None:
            # Şerit çizgisi yalnızca yolda aranır (gökyüzü, direk, köprü kenarı çizgi sanılmasın)
            serit.yol_maskesi = lambda h, w: yaya.yol.maske(h, w, 4, min_arac=1, genislet=0.03,
                                                            min_toplam=3)

    # Kırmızı ışık: yalnızca sabit kamerada (drone'dan lambanın rengi görünmez)
    isik = kirmizi = None
    isik_ortak = False
    if a.sabit and not a.isik_kapali:
        from ihlal.isik import IsikDurumu, KirmiziIsikDenetimi
        isik_ortak = ek_coco and not a.dilim       # lambalar araç tespitiyle aynı geçişte bulunur
        isik = IsikDurumu(model_yolu=None if isik_ortak else coco, cihaz=a.cihaz)
        kirmizi = KirmiziIsikDenetimi(isik)
        if a.kirmizi_say:
            isik.benzetim = [tuple(float(v) for v in ar.split("-")) for ar in a.kirmizi_say.split(",")]
            print(f"[UYARI] BENZETİM: {a.kirmizi_say} s aralığında ışık kırmızı sayılıyor")

    # Plaka: yalnızca sabit kamerada ve plaka modeli eğitildiyse; kanıta eklenir
    plaka = plaka_okuyucu = None
    if a.sabit and model_yolu("plaka.pt"):
        from ihlal.plaka import PlakaOkuyucu, PlakaOylayici
        plaka_okuyucu = PlakaOkuyucu(model_yolu("plaka.pt"), cihaz=a.cihaz, bicim=a.plaka_bicimi)
        plaka = PlakaOylayici(plaka_okuyucu)

    # Plaka görüntüsü: kaza ve kırmızı ışıkta aracın ve plakasının en iyi fotoğrafı (metin okunamasa da)
    plaka_foto = None
    if a.sabit and not a.plaka_goruntu_kapali:
        from ihlal.plaka_kayit import PlakaKayitci
        plaka_foto = PlakaKayitci(a.cikti, plaka_okuyucu)

    # Bütün araçların yeri ve plakası: araclar.csv (sabit kamera); web arayüzünde araca tıklayınca gösterilir
    arac_kaydi = temiz = None
    if a.arayuz or (plaka_okuyucu is not None and not a.arac_kaydi_kapali):
        from ihlal.arac_kayit import AracKaydi
        arac_kaydi = AracKaydi(a.cikti, islem_fps, plaka_okuyucu)
    if a.arayuz:
        temiz = ArkaPlanYazici(lambda w, h: cv2.VideoWriter(
            os.path.join(a.cikti, "temiz.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), islem_fps, (w, h)))

    turler = [b.tur for b in bolgeler]
    if akis is not None:
        turler.append("ters_yon")
    if serit is not None:
        turler.append("serit_ihlali")
    if sahne is not None:
        turler += [t for s, t in motor.sahne_kurallari.items() if s in sahne.adlar.values()]
    if yaya is not None:
        turler.append("yaya_gecit_disi")
    if kirmizi is not None:
        turler.append("kirmizi_isik")
    # Kaza: ihlal kuralı değil, ayrı olay; yalnızca sabit kamerada (drone'da kutular çok küçük)
    kaza = None
    if a.sabit:
        from ihlal.kaza import KazaDenetimi
        kaza = KazaDenetimi()
        turler.append("kaza")
    # Kaza sınıflandırıcısı (modeller/kaza.pt, sabit kamerada varsayılanda açık): kuralın kaçırdığı kazalar
    kaza_sinif = None
    kaza_model = model_yolu("kaza.pt")
    if a.sabit and not a.kaza_sinif_kapali and kaza_model:
        from ihlal.kaza_siniflandirici import KazaSiniflandirici
        # kaza_ek*.pt varsa olasılıkların ortalaması alınır (yanlış alarm azalır)
        ekler = sorted(glob.glob(os.path.join(os.path.dirname(kaza_model), "kaza_ek*.pt")))
        kaza_sinif = KazaSiniflandirici([kaza_model, *ekler], cihaz=a.cihaz)
    # Kaza sonrası belirti: akan trafikte duran araç (otoyol ve tek araçlı kazalar)
    duran_arac = None
    if a.sabit and not a.duran_arac_kapali:
        from ihlal.kaza_duran import DuranArac
        duran_arac = DuranArac()
    kaza_son: list = []    # çizim için: (t, bölge kutusu)
    klip = None
    if a.sabit and not a.klip_kapali:
        from ihlal.klip import KanitKlibi
        klip = KanitKlibi(os.path.join(a.cikti, "klip"))
    # Kavga: insanlar arasında, ihlal değil ayrı olay; yalnızca sabit kamerada (drone'dan kişiler çok küçük)
    kavga = None
    if a.sabit and not a.kavga_kapali and model_yolu("kavga.pt"):
        from ihlal.kavga import KavgaDenetimi
        kavga = KavgaDenetimi(model_yolu("kavga.pt"), cihaz=a.cihaz, gorunum_yolu=model_yolu("kavga_gorunum.pt"))
        # Kişiler COCO YOLO26s'ten alınır: MOBESE modeli trafik/drone verisiyle eğitildi, iç mekân ve yakın
        # plan güvenlik kamerasında kişileri zayıf buluyor (kavga test kliplerinde çoğu karede 0-1 kişi)
        kisi_modeli = tespit_modelleri[1][0] if ek_coco else model_yukle(coco)
        turler.append("kavga")
    kavga_son: list = []   # çizim için: (t, bölge kutusu) son kavga olayları
    # Görüntü kesilince geçmişi geçersiz olan denetimler (sabit kamera; motorlar ayrıca sıfırlanır)
    sahneye_bagli = [x.sahne_degisti for x in (yaya, kaza, kaza_sinif, duran_arac, kavga, kirmizi) if x is not None]
    sahneye_bagli += [x.sifirla for x in (serit, duragan) if x is not None]
    sayac = {t: 0 for t in dict.fromkeys(turler)}
    if not sayac:
        raise SystemExit("[HATA] Değerlendirilecek kural yok (akış kapalı, bölge/sahne modeli yok)")

    print(f"[*] Kaynak: {a.kaynak} ({'video' if kaynak.video else 'klasör'}, "
          f"{kaynak.fps:.1f} FPS, her {atla}. kare -> {islem_fps:.1f} FPS)")
    print(f"[*] Tespit: {' + '.join(str(m.ckpt_path or '?') for m, _ in tespit_modelleri)} "
          f"{sorted(set(siniflar.values()))}")
    print(f"[*] Kurallar: " + ", ".join(ETIKETLER[t] for t in sayac)
          + f"  (kaynaklar: {'akış ' if akis else ''}{'şerit-çizgileri ' if serit else ''}"
            f"{'sahne-modeli ' if sahne else ''}"
            f"{'bölgeler' if bolgeler else ''})")

    # Delil bilgisi (dosya ve model özetleri) analiz sürerken arka planda hesaplanır
    basladi = dt.datetime.now().isoformat(timespec="seconds")
    modeller_ = [a.model, *(a.sahne_modeli or [])] + ([a.ek_model] if len(tespit_modelleri) > 1 else [])
    if a.sabit:
        modeller_ += [coco] + [y for y, x in ((model_yolu("plaka.pt"), plaka), (kaza_model, kaza_sinif), (model_yolu("kavga.pt"), kavga),
                                              (model_yolu("kavga_gorunum.pt"), kavga)) if x is not None and y]
    ayarlar = kullanilan_ayarlar(a, islem_fps, **{"Kaza modeli": kaza_sinif, "Kavga tespiti": kavga})
    delil = ThreadPoolExecutor(1).submit(delil_bilgisi, a.kaynak, video_adi, modeller_, ayarlar, basladi)

    os.makedirs(os.path.join(a.cikti, "kanit"), exist_ok=True)
    csv_yol = os.path.join(a.cikti, "ihlaller.csv")
    csv_dosya = open(csv_yol, "w", newline="", encoding="utf-8-sig")
    yazici = csv.writer(csv_dosya)
    yazici.writerow(["ihlal", "kaynak", "arac_id", "arac_sinifi", "kare", "zaman_s",
                     "x1", "y1", "x2", "y2", "kanit_goruntusu", "plaka"])

    video = None
    if a.video:
        video_yol = os.path.join(a.cikti, "sonuc.mp4")
        video = ArkaPlanYazici(lambda w, h: cv2.VideoWriter(
            video_yol, cv2.VideoWriter_fourcc(*"mp4v"), islem_fps, (w, h)),
            en_cok_genislik=a.video_genislik)
    if a.goster:
        cv2.namedWindow("Trafik Ihlal", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Trafik Ihlal", 1280, 720)

    # Plakası oylanan araçların CSV satırları oylama bitene kadar bekletilir
    bekleyen: dict[int, list[list]] = {}

    def plakalari_yaz(biten: dict[int, str]) -> None:
        for iz_id, metin in biten.items():
            for satir in bekleyen.pop(iz_id, []):
                yazici.writerow(satir + [metin])
            if metin:
                print(f"  [PLAKA] arac=#{iz_id} plaka={metin}")
        if biten:
            csv_dosya.flush()

    tespit_sureleri: list[float] = []

    def tespitli_kareler():
        """Kareleri araç ve kişi tespitleriyle verir. Arka planda bir sonraki kareyi hazırlar: kurallar, plaka ve
        çizim önceki karede çalışırken ekran kartı beklemez."""
        for ad, kare, t in onden_getir(kaynak):
            if kare is None:
                print(f"[UYARI] Kare okunamadı: {ad}")
                continue
            basla = time.perf_counter()
            ham = []
            for sira, (m, m_siniflar) in enumerate(tespit_modelleri):
                istenen = list(m_siniflar) + ([IsikDurumu.TRAFIK_LAMBASI] if isik_ortak and sira == 1 else [])
                if a.dilim:
                    ham.append(dilimli_tespit(m, kare, dilim=a.dilim, dilim_imgsz=a.dilim_imgsz,
                                              tam_imgsz=a.imgsz, conf=a.conf, classes=list(m_siniflar),
                                              device=a.cihaz, half=(a.cihaz == "cuda")))
                else:
                    ham.append(m.predict(kare, classes=istenen, conf=a.conf, imgsz=a.imgsz,
                                         device=a.cihaz, half=(a.cihaz == "cuda"), verbose=False)[0])
            tespit_sureleri.append(time.perf_counter() - basla)
            yield ad, kare, t, ham, kavga.kisileri_bul(kisi_modeli, kare, a.cihaz) if kavga is not None else None

    t0 = time.perf_counter()
    toplam = kaynak.islenecek
    ilerleme_adim = max(1, (toplam or 500) // 100)   # ~%1'de bir ilerleme satırı (arayüz için)
    islenen = 0
    t = 0.0
    kullanilan_adlar: set[str] = set()
    canli_son = 0.0
    art_arda_kopma = 0
    onceki_kucuk = None
    son_boy_px = 100.0   # karede araç yoksa son bilinen araç boyu (px) kullanılır
    try:
        for ad, kare, t, ham, kisiler in onden_getir(tespitli_kareler(), 2):
            onceki_kopma = dengeleyici.kopma_sayisi
            M = np.eye(3) if a.sabit else dengeleyici.guncelle(kare)
            kopma = dengeleyici.kopma_sayisi > onceki_kopma
            art_arda_kopma = art_arda_kopma + 1 if kopma else 0
            if a.sabit:
                # Sabit kamerada dengeleyici yok; kurgulu kayıtta (yakınlaştırma, başka kameraya
                # geçiş) ya da PTZ kamera döndüğünde öğrenilen yol, geçit ve çizgiler geçersizdir.
                kucuk = kucuk_gri(kare)
                if onceki_kucuk is not None and sahne_kesildi(onceki_kucuk, kucuk):
                    art_arda_kopma = SAHNE_KESME_KARE
                    for sifirla in sahneye_bagli:
                        sifirla()
                    kaza_son.clear()
                    kavga_son.clear()
                onceki_kucuk = kucuk
            if art_arda_kopma == SAHNE_KESME_KARE:
                # Sahne değişti: eski konumlar/akış yeni sahneyle karşılaştırılamaz
                takipciler = {s: tk.yeni_sahne() for s, tk in takipciler.items()}
                motor.sahne_degisti()
                motor_insan.sahne_degisti()
                if arac_kaydi is not None:
                    arac_kaydi.sahne_degisti()
                print(f"  [*] Sahne değişimi algılandı ({ad}); takip ve akış sıfırlandı")

            sonuc = ham[0] if len(ham) == 1 else birlestir(ham, [h for _, h in tespit_modelleri])
            if sahne is not None:
                sahne.guncelle(kare, M, zorla=(art_arda_kopma == SAHNE_KESME_KARE))
            if serit is not None:
                kutular = sonuc.boxes.xyxy.cpu().numpy() if sonuc.boxes is not None else np.empty((0, 4))
                if boyut.tipik("arac") is not None:
                    son_boy_px = boyut.tipik("arac")
                serit.guncelle(kare, M, t, son_boy_px, kutular)   # tüm kutular (insan dahil) maskelenir
            izler_sinif = izleri_cikar(sonuc, M, takipciler, siniflar, boyut,
                                       {"insan": a.insan_conf})
            izler = izler_sinif["arac"]
            if duragan is not None:
                izler = duragan.suz(izler)   # çalı, çöp kutusu gibi kıpırdamayan şüpheli 'araç'lar
            insanlar = izler_sinif.get("insan", [])
            yeni = motor.guncelle(t, ad, izler)
            if kirmizi is not None:
                lambalar = None
                if isik_ortak:
                    k = ham[1].boxes
                    sec = (k.cls == IsikDurumu.TRAFIK_LAMBASI) & (k.conf >= isik.ayarlar.conf)
                    lambalar = k.xyxy[sec].cpu().numpy()
                isik.guncelle(kare, t, kutular=lambalar)
                yeni += kirmizi.guncelle(t, ad, izler)
            if kaza is not None:
                kaza.kare_genisligi = kare.shape[1]
                # sınıflandırıcı ya da duran araç kuralı aynı kazayı az önce yazdıysa ikinci kez yazılmaz
                kural_kaza = [ih for ih in kaza.guncelle(t, ad, izler) if not yakinda_kaza(kaza_son, t, ih.kutu, 10, 1, 1)]
                yeni += kural_kaza
                kaza_son += [(t, ih.kutu) for ih in kural_kaza]
            if kaza_sinif is not None:
                for ol in kaza_sinif.guncelle(t, kare, np.array([iz.kutu for iz in izler]).reshape(-1, 4),
                                              np.array([iz.guven for iz in izler])):
                    if yakinda_kaza(kaza_son, t, ol.kutu, 10, 1, 1):
                        continue     # kural aynı kazayı az önce yazdı
                    yeni.append(Ihlal("kaza", "siniflandirici", 0, "arac", ol.t, ad, ol.kutu))   # zaman: alarm anı (kare: doğrulama anı)
                    kaza_son.append((t, ol.kutu))
            if duran_arac is not None:
                guvenli = [iz.kutu for iz in izler if iz.guven >= 0.15]
                for ol in duran_arac.guncelle(t, np.array(guvenli).reshape(-1, 4), min(kare.shape[:2])):
                    if yakinda_kaza(kaza_son, t, ol.kutu, 15, 2, 2):
                        continue     # aynı kaza kural ya da sınıflandırıcıyla yazıldı
                    yeni.append(Ihlal("kaza", "duran_arac", 0, "arac", ol.t, ad, ol.kutu))
                    kaza_son.append((t, ol.kutu))
            kaza_son = [x for x in kaza_son if t - x[0] <= 15.0]
            if kavga is not None:
                kucuk_kare, oran, *kutular = kisiler
                for ol in kavga.guncelle(t, kucuk_kare, *kutular):
                    kutu = tuple(v / oran for v in ol.kutu)
                    yeni.append(Ihlal("kavga", "siniflandirici", 0, "insan", t, ad, kutu))
                    kavga_son.append((t, kutu))
                kavga_son = [x for x in kavga_son if t - x[0] <= 3.0]
            motor_insan.guncelle(t, ad, insanlar)
            if yaya is not None:
                yeni += yaya.guncelle(t, ad, insanlar, izler)

            olay_adlari = [olay_adi(ih, ad, kullanilan_adlar) for ih in yeni]
            # Plaka çizimden önce, temiz kareden okunur; ihlalden sonraki karelerde de okunup oylanır
            if plaka is not None:
                for ih in yeni:
                    if ih.sinif != "insan" and ih.iz_id:   # iz 0 (kaza bölgesi): plaka_kayit okur
                        plaka.baslat(ih.iz_id, kare, ih.kutu, t)
                biten_plaka = plaka.guncelle(kare, izler, t)

            if plaka_foto is not None:
                for ih, dosya_adi in zip(yeni, olay_adlari):
                    if ih.tur in PLAKA_FOTO_TURLERI:
                        plaka_foto.olay(dosya_adi, ih.tur, t, ih.iz_id, ih.kutu, izler, olay_t=ih.zaman_s)
                for k in plaka_foto.guncelle(t, kare, izler):
                    print(f"  [PLAKA-FOTO] {k['tur']} arac=#{k['arac_id']} {k['arac_goruntusu']}"
                          + (f" plaka={k['plaka_metni']}" if k["plaka_metni"] else
                             f" plaka={k['bicim_disi_metin']} (biçim dışı)" if k["bicim_disi_metin"] else
                             (" (plaka görüntüsü var)" if k["plaka_goruntusu"] else " (plaka bulunamadı)")))
            if klip is not None:
                klip.kare(t, kare)     # çizimden önce: klipte temiz kare + olay kutusu
            if arac_kaydi is not None:
                for no, metin in arac_kaydi.guncelle(t, kare, izler):
                    print(f"  [ARAC-PLAKA] arac=#{no} t={t:.1f}s plaka={metin}")
                for ih in yeni:
                    if ih.sinif != "insan" and ih.tur != "kavga":
                        arac_kaydi.olay(ih.tur, ih.zaman_s, ih.iz_id, ih.kutu)
            if temiz is not None:
                o = min(1.0, 1280 / kare.shape[1])      # çizimden önce kopyalanır
                kucultulmus = cv2.resize(kare, (int(kare.shape[1] * o) // 2 * 2, int(kare.shape[0] * o) // 2 * 2),
                                         interpolation=cv2.INTER_AREA)
                temiz.yaz(kucultulmus)
                if time.monotonic() - canli_son >= 1.0:
                    canli_son = time.monotonic()
                    canli_goruntu_yaz(os.path.join(a.cikti, "canli.jpg"), kucultulmus)
            # Çizim yalnızca gerektiğinde: video/pencere açıksa veya kanıt fotoğrafı lazımsa
            cizili = None
            if a.video or a.goster or yeni:
                cizili = kare   # orijinal kare bir daha kullanılmıyor; kopyalamaya gerek yok
                M_inv = np.linalg.inv(M)
                if sahne is not None:
                    sahne.ciz(cizili, M)
                if bolgeler:
                    bolgeleri_ciz(cizili, bolgeler, M_inv)
                if akis is not None:
                    akis_ciz(cizili, akis, M_inv, t)
                if serit is not None:
                    serit_ciz(cizili, serit, M_inv)
                if kirmizi is not None:
                    isik_ciz(cizili, isik, kirmizi, M_inv)
                ihlalli = dict(motor.ihlalli_izler)
                for denetim in (kirmizi, kaza):
                    for i, tr in (denetim.ihlalli_izler if denetim else {}).items():
                        ihlalli[i] = ihlalli.get(i, []) + tr
                etiket_yerleri = []   # araç ve insan etiketleri birbirinin üstüne binmesin
                araclari_ciz(cizili, izler, ihlalli, hareket_durumlari(motor, izler, t),
                             dolu=etiket_yerleri)
                araclari_ciz(cizili, insanlar, yaya.ihlalli_izler if yaya else {},
                             hareket_durumlari(motor_insan, insanlar, t),
                             renk=INSAN_RENGI, dolu=etiket_yerleri)
                if kavga_son:
                    kavga_ciz(cizili, [k for _, k in kavga_son])
                kaza_cizim = [k for t0, k in kaza_son if t - t0 <= 3.0]
                if kaza_cizim:
                    kavga_ciz(cizili, kaza_cizim, "KAZA")

            for ih, dosya_adi in zip(yeni, olay_adlari):
                sayac[ih.tur] += 1
                kanit = dosya_adi + ".jpg"
                yaz(os.path.join(a.cikti, "kanit", kanit), cizili)
                if klip is not None and ih.tur in ("kaza", "kavga"):
                    klip.olay(dosya_adi, ih.zaman_s, ih.kutu, ETIKETLER[ih.tur])
                x1, y1, x2, y2 = (int(v) for v in ih.kutu)
                satir = [ih.tur, ih.bolge, ih.iz_id, ih.sinif, ad, f"{ih.zaman_s:.2f}",
                         x1, y1, x2, y2, kanit]
                if plaka is not None and ih.sinif != "insan" and ih.iz_id:
                    bekleyen.setdefault(ih.iz_id, []).append(satir)
                else:
                    yazici.writerow(satir + [""])
                print(f"  [IHLAL] {ETIKETLER[ih.tur]:<15} kaynak={ih.bolge:<20} "
                      f"arac=#{ih.iz_id} ({ih.sinif}) kare={ad} t={ih.zaman_s:.1f}s")
            if plaka is not None:
                plakalari_yaz(biten_plaka)

            if cizili is not None:
                panel_ciz(cizili, ad, sayac, kopma)
            if video is not None:
                video.yaz(cizili)
            if a.goster:
                cv2.imshow("Trafik Ihlal", cizili)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[*] Kullanıcı durdurdu.")
                    break
            islenen += 1
            if islenen % ilerleme_adim == 0:
                print(f"[ILERLEME] {islenen}/{toplam or '?'}", flush=True)
    finally:
        if plaka is not None:
            plakalari_yaz(plaka.hepsini_bitir())
        for satirlar in bekleyen.values():   # (oylamaya girmeden kalan olursa)
            for satir in satirlar:
                yazici.writerow(satir + [""])
        csv_dosya.close()
        if klip is not None:
            klip.kapat()
        if plaka_foto is not None:
            plaka_foto.hepsini_bitir()
        if video is not None:
            video.kapat()
        if temiz is not None:
            temiz.kapat()
        if arac_kaydi is not None:
            arac_kaydi.yaz()
        if a.goster:
            cv2.destroyAllWindows()

    sure = time.perf_counter() - t0
    print(f"\n[*] {islenen} kare {sure:.1f} s'de işlendi ({islenen / max(sure, 1e-9):.1f} FPS)")
    if len(tespit_sureleri) > 1:      # ilk kare GPU ısınması, ortalamaya katılmaz
        print(f"[*] Araç tespiti ortalama {np.mean(tespit_sureleri[1:]) * 1000:.0f} ms/kare")
    if dengeleyici.kopma_sayisi:
        print(f"[UYARI] {dengeleyici.kopma_sayisi} karede kamera hareketi kestirilemedi")
    if serit is not None and getattr(serit, "yetersiz_cozunurluk", False):
        print(f"[UYARI] Araçlar çok küçük (< {serit.ayarlar.min_arac_px:.0f} px): şerit ihlali "
              "denetlenmedi; daha alçak uçuş ya da daha yüksek çözünürlük gerekir")
    if isik is not None:
        adlar = {"kirmizi": "kırmızı", "yesil": "yeşil", "sari": "sarı", None: "okunamadı"}
        print("[*] Işık: " + ", ".join(f"{adlar[d]} {s:.0f} s" for d, s in isik.ozet(t).items())
              + f"; durma çizgisi: {[len(c.duranlar) for c in kirmizi.cizgiler]} duran araç")
        print("[*] Işık geçmişi: " + " ".join(f"{t0:.0f}:{adlar[d]}" for t0, d in isik.gecmis[:40]))
    print("[*] İhlal özeti: " + ", ".join(f"{ETIKETLER[t]}={n}" for t, n in sayac.items()))
    from ihlal.rapor import rapor_yaz, sonuc_json_yaz
    bilgiler = []
    notlar = []
    if isik is not None:
        if isik.ozet(t).get("kirmizi", 0) >= 1:
            bilgiler.append(("Kırmızı ışık", f"{isik.ozet(t)['kirmizi']:.0f} sn"))
        if not sayac.get("kirmizi_isik") and not any(len(c.duranlar) >= kirmizi.ayarlar.min_duran for c in kirmizi.cizgiler):
            notlar.append("Kırmızı ışık kontrol edilemedi, çünkü kayıtta kırmızıda bekleyen araç olmadığı "
                          "için durma çizgisi belirlenemedi.")
        if a.kirmizi_say:
            notlar.append(f"BENZETİM: {a.kirmizi_say} s aralığında ışık, lambadan bağımsız olarak kırmızı "
                          "sayıldı. Bu aralıktaki kırmızı ışık ihlalleri gerçek ihlal değildir.")
    if delil.result()["sha256"]:
        print(f"[*] Video SHA-256: {delil.result()['sha256']}")
    print(f"[*] Sonuçlar: {csv_yol}")
    sonuc_json_yaz(a.cikti, video=video_adi, sure_s=t, kamera="sabit" if a.sabit else "drone", islem_s=sure,
                   turler=list(sayac), bilgiler=bilgiler, notlar=notlar, plaka_denendi=plaka is not None,
                   delil=delil.result())
    print(f"[*] Rapor: {rapor_yaz(a.cikti)}")
    if a.arayuz and os.path.exists(os.path.join(a.cikti, "canli.jpg")):
        os.remove(os.path.join(a.cikti, "canli.jpg"))


if __name__ == "__main__":
    main()
