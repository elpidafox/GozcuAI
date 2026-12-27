# GözcüAI

GözcüAI, drone ve sabit trafik kamerası (MOBESE) kayıtlarında trafik ihlali, kaza ve kavga arar. Bulduğu her olayın fotoğrafını ve saatini kaydeder, kaza ve kavgada kısa bir klip de keser. Sabit kamerada aracın plakasını okur. Son kararı görevli verir.

Modellerin hepsi YOLO26 ailesindendir (YOLO26s, YOLO26s-seg, YOLO26s-cls). Eğitimde hazır, açık veri setleri kullandık, elle etiketleme yapmadık. Program kayıtlı video ile çalışır, canlı yayına bağlanmaz.

| Yeni analiz | Olay inceleme |
|---|---|
| ![Yeni analiz ekranı](arayuz/ekran/yeni_analiz.png) | ![Olay inceleme ekranı](arayuz/ekran/inceleme.png) |

## Hızlı başlangıç (kurulum gerektirmez)

1. [Releases](https://github.com/elpidafox/GozcuAI/releases/latest) sayfasından `GozcuAI.exe` dosyasını indirin (yaklaşık 300 MB).
2. Çift tıklayın. Python veya başka bir kurulum gerekmez. DirectX 12 destekli bir ekran kartı varsa (DirectML) kullanılır, yoksa işlemciyle çalışır.
3. Exe imzasız olduğu için Windows "bilinmeyen uygulama" uyarısı verebilir: **Ek bilgi → Yine de çalıştır**.
4. "Yeni analiz" ekranına videoyu sürükleyin (MP4, MKV, WEBM, AVI, MOV), kamera türünü seçin ve analizi başlatın.

Exe ilk açılışta kendini `%LOCALAPPDATA%\GozcuAI` klasörüne açar. Sonuçlar oradaki `sonuclar` klasöründedir, arayüzden ZIP olarak da indirilir.

## Neleri bulur

### İhlaller

Kurallar araçlar içindir. Tek istisna sabit kamerada geçit dışından karşıya geçen yayadır.

| İhlal | Kamera | Yöntem |
|---|---|---|
| Sürekli çizgiyi geçerek şerit değiştirme | Drone, sabit | Şerit çizgileri görüntü işlemeyle bulunur, sürekli/kesikli ayrımı uzunluktan yapılır. Aracın son 3 saniyelik yolu sürekli çizgiyi keserse ihlal yazılır. |
| Ters yön | Drone | Her bölgenin akış yönü videodaki trafikten öğrenilir, çoğunluğa ters giden araç ihlaldir. Sabit kamerada kapalıdır: yerden bakışta karşılıklı şeritler görüntüde üst üste biner. |
| Yaya geçidinde durma / park | Drone, sabit | Yaya geçidi segmentasyon modeli (drone'da ayrıca zebra deseni doğrulaması). Geçit üzerinde duran araç. |
| Kırmızı ışıkta geçme | Sabit | Trafik lambasının rengi okunur. Durma çizgisi, kırmızıda duran araçlardan öğrenilir. |
| Yaya geçidi dışından karşıya geçme | Sabit | Yol üzerinde, geçit alanı dışında karşıya geçen insan. |

İki kural kapalı. Refüj modeli araç girilemeyen her alanı refüj saydı ve yanlış alarm verdi, bu yüzden refüje giriş kuralını kapattık. Emniyet şeridi için drone bakışlı, açık lisanslı veri seti bulamadık.

### Kaza ve kavga (yalnızca sabit kamera)

| Olay | Yöntem |
|---|---|
| Trafik kazası | Birbirine yakın araç kümelerinin hareket görüntüsünü sınıflandıran YOLO26s-cls kaza modeli, alarmdan sonra bölgede yeni bir aracın durduğunu arayan duruş doğrulaması ve akan trafikte duran araç kuralı |
| Kavga | İnsan kümelerinde hareket ve görünüm modelleri (YOLO26s-cls). İki modelin olasılıklarından küçüğünün son 4 ölçümdeki ortalaması 0,6'yı geçerse olay yazılır. |

### Plaka okuma (sabit kamera)

YOLO26s plaka tespit modeli ve [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr). Plaka ihlalden sonraki 3 saniye boyunca tekrar tekrar okunur ve sonuç karakter karakter oylanır. Yeterince büyük görünen diğer araçların plakaları da `araclar.csv` dosyasına yazılır.

## Ölçüm sonuçları

Kaza ve kavgayı programın tamamını çalıştırıp video video ölçtük. Kaza testindeki videolar eğitimde ve eşik seçiminde kullanılmadı. Ara sürümleri de aynı videolarda denediğimiz için kaza sonucu biraz iyimser olabilir.

| Model | Test verisi | Sonuç |
|---|---|---|
| Drone araç/insan (YOLO26s, dilimli) | VisDrone doğrulama | Araç mAP50 %87,5; insan %73,4 |
| MOBESE araç (YOLO26s) + COCO YOLO26s | UA-DETRAC test | AP50 %86,5; F1 0,885 |
| Yaya geçidi (YOLO26s-seg) | Roboflow doğrulama | Maske mAP50 %95,1 |
| Plaka tespiti (YOLO26s) | Doğrulama | mAP50 %99,0 |
| Plaka okuma (oylama) | Polonya 4K, 72 araç izi | Doğruluk %81 |
| Kavga | RWF-2000 doğrulama, 400 klip | Duyarlılık %83; yanlış alarm %8; doğruluk %87,5 |
| Kavga | Gözetim kamerası testi, 80 klip | Duyarlılık %88; doğruluk %82,5 |
| Kavga | 19 kavgasız trafik videosu | Yanlış alarm 0 |
| Kaza | ACCIDENT test, 201 klip | Duyarlılık %42,3; kazasız trafikte dakikada 1,8 yanlış alarm |

Kaza modeli kazaların yarısından fazlasını kaçırıyor. Bu haliyle kazayı kendi başına bildirecek düzeyde değil, görevliye bakılacak anları gösterir.

RTX 4060 ekran kartlı dizüstü bilgisayarda 30 saniyelik 1080p sabit kamera kaydı yaklaşık 26 saniyede, aynı uzunlukta 1080p drone kaydı dilimli tespitle 52 saniyede işlendi.

## Python ile çalıştırma

Python 3.12 ile denedik. Ekran kartını kullanmak için CUDA'lı PyTorch'u ayrıca kurun ([pytorch.org](https://pytorch.org/get-started/locally/)).

```bash
pip install -r requirements.txt
```

Eğittiğimiz modeller `modeller/` klasöründe. Hazır COCO modeli `yolo26s.pt` ana klasörde duruyor.

Web arayüzü (`GozcuWeb.bat` ile de açılır, başka bilgisayardan erişilemez):

```bash
python arayuz/sunucu.py        # http://127.0.0.1:8765
```

Pencereli program (videoyu `GozcuAI.bat` dosyasının üzerine sürükleyerek de açılır):

```bash
python gozcu.py video.mp4
```

Komut satırı, arayüz olmadan aynı analizi yapar:

```bash
python calistir.py --kaynak video.mp4 --sabit --video     # sabit kamera
python calistir.py --kaynak video.mp4 --video             # drone
```

Sahne modelleri kamera türüne göre `modeller/` klasöründen seçilir. Drone kaydında kare 640 piksellik dilimlere bölünerek taranır (SAHI yöntemi). Küçük araçlar böyle daha iyi bulunuyor ama işlem yavaşlıyor, `--dilim 0` ile kapatılır.

Bütün seçenekler: `python calistir.py --help`

Çıktı klasöründe (`--cikti`, verilmezse `cikti/`):

- `ihlaller.csv`: tür, kural, araç kimliği, zaman, kutu, kanıt dosyası, plaka
- `rapor.html`: tarayıcıda açılan rapor (kanıt karesi, aracın yakın görüntüsü, plaka)
- `kanit/`: ihlal anının işaretli fotoğrafı
- `klip/`: kaza ve kavganın 3 saniye öncesi ve sonrası
- `sonuc.mp4`: işaretli video (`--video` ile)
- `araclar.csv`: sabit kamerada görülen bütün araçlar, ilk göründükleri an ve okunan plakaları
- `olaylar.csv`: olay listesi (kayıt saati, görevlinin kararı ve notuyla)
- `sonuc.json`: sonuçlar, kullanılan ayarlar ve videonun SHA-256 özeti
- `inceleme.json`: görevlinin kararları ve elle eklenen olaylar

## Olay inceleme

Görevli web arayüzünde her olayı Doğru, Yanlış ya da Emin değil olarak işaretler, not yazar, sistemin kaçırdığı olayı da kendisi ekler. Bu kararlar rapora ve Excel listesine geçer. Modeller bu kararlarla kendiliğinden yeniden eğitilmez.

Kamera adı, yer ve kaydın başlangıç saati girilirse olaylar gerçek saatle listelenir. Birden fazla kayıt birlikte yüklenebilir. "Olaylar" ekranı bütün kayıtların olaylarını kamera, tür, karar ve tarihe göre süzer. "Videoyu doğrula" düğmesi, eldeki videonun analiz edilen videoyla aynı olup olmadığını SHA-256 özetinden denetler.

## Proje yapısı

| Klasör / dosya | İçerik |
|---|---|
| `ihlal/` | Asıl kod: tespit, takip, görüntü dengeleme, ihlal kuralları, kaza, kavga, plaka |
| `calistir.py` | Analiz programı (komut satırı) |
| `arayuz/` | Web arayüzü (`sunucu.py`, `static/index.html`) |
| `gozcu.py` | Pencereli program |
| `bolge_ciz.py`, `bolgeler/` | Elle bölge çizme aracı ve örnek bölge dosyaları (deneme ve gösterim için) |
| `egitim/` | Veri hazırlama, model eğitimi, ölçüm ve istatistik betikleri |
| `tests/` | Otomatik testler |
| `exe/` | Kurulumsuz exe'nin üretimi (`paketle.py`, başlatıcı `Baslat.cs`) |
| `modeller/` | Sistemin kullandığı eğitilmiş modeller |
| `videolar/kaynaklar.txt` | Denemelerde kullanılan bütün videoların kaynağı ve lisansı |

## Testler

```bash
python -m pytest
```

237 test var, ekran kartı ve video istemez. Kuralları, araç takibini, kaza ve kavga kararlarını, plaka oylamasını ve web sunucusunun güvenliğini yapay verilerle dener.

## Ölçümleri yeniden üretme

Yukarıdaki kaza ve kavga sayıları ölçüm kayıtlarından çıkıyor. Kayıtlar büyük olduğu için depoya koymadık, [Releases](https://github.com/elpidafox/GozcuAI/releases/latest) sayfasındaki `olcum_kayitlari.zip` dosyasında. Zip'i proje klasörüne açıp şunu çalıştırın:

```bash
python egitim/istatistik.py --cikti cikti/istatistik.json   # Wilson aralıkları, McNemar testleri
```

## Exe'yi yeniden üretme

```bash
pip install --no-deps --target cikti/ort_dml onnxruntime-directml
python egitim/onnx_cevir.py cikti/onnx
python exe/paketle.py          # cikti/exe/GozcuAI.exe
```

## Veri setleri ve lisanslar

| Veri seti | Kullanım | Lisans |
|---|---|---|
| [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) | Drone araç/insan tespiti | Akademik, ticari olmayan kullanım |
| UA-DETRAC | Sabit kamera araç tespiti | Akademik, ticari olmayan kullanım |
| Roboflow Universe veri setleri | Yaya geçidi, yol, refüj, plaka modelleri | Açık lisanslar (CC BY 4.0 vb.) |
| [Surveillance Camera Fight Dataset](https://github.com/seymanurakti/fight-detection-surv-dataset) | Kavga eğitimi ve testi | MIT |
| [RWF-2000](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) | Kavga eğitimi ve testi | Yalnızca akademik araştırma |
| [farazv2/violence-detection-violence-class](https://huggingface.co/datasets/farazv2/violence-detection-violence-class) | Kavga görünüm modeli | MIT |
| [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) | Kaza modeli eğitimi ve testi | CC BY-NC-SA 4.0 |

Veri setlerini ve ham videoları boyutları ve lisansları yüzünden depoya koymadık. Denediğimiz videoların kaynakları `videolar/kaynaklar.txt` dosyasında.

## Lisans

Kod [GNU AGPL-3.0](LICENSE) lisansıyla dağıtılır. Tespit için kullanılan [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) kütüphanesi ve depodaki hazır model dosyası `yolo26s.pt` Ultralytics'e aittir ve AGPL-3.0 lisanslıdır.

`modeller/` klasöründeki modeller, eğitildikleri veri setlerinin kullanım şartlarına da bağlıdır. Ticari olmayan kullanım şartı olan veri setleriyle eğitilen araç, kavga ve kaza modelleri (`arac.pt`, `arac_mobese.pt`, `kavga.pt`, `kavga_gorunum.pt`, `kaza.pt`) yalnızca akademik ve ticari olmayan amaçlarla kullanılabilir.
