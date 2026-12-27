"""
Araç tespit modelini havadan çekilmiş görüntülerle eğitir (VisDrone).

Neden: COCO modeli araçları çoğunlukla yandan/önden görmüş; tepeden bakan
drone görüntüsünde bazı araçları kaçırıyor. VisDrone 10 binden fazla drone
görüntüsü içerir (car, van, truck, bus, motor, pedestrian, ...).

Veri seti ilk çalıştırmada Ultralytics tarafından OTOMATİK indirilir ve YOLO
formatına çevrilir (~2,3 GB). Kendi etiketlediğiniz kareler varsa (ör. Roboflow
"YOLOv11 detection" dışa aktarımı) --veri ile o data.yaml verilebilir.

Süre (RTX 4060 Laptop, imgsz 1024): epoch başına ~12 dk (ölçüldü).
50 epoch ≈ 10 saat; gece çalıştırılması önerilir.

Kullanım:
    python egitim/egit_tespit.py                       # VisDrone, 50 epoch
    python egitim/egit_tespit.py --epoch 3             # hızlı deneme
    python egitim/egit_tespit.py --veri veri/kendi/data.yaml

    # 2. aşama: 1. aşama modelinden, 2 sınıf (arac/insan), 1280, kosinüs, mixup
    python egitim/ikili_veri.py
    python egitim/egit_tespit.py --asama2

Çıktı: modeller/<ad>.pt  (calistir.py --model modeller/arac.pt)
"""

import argparse
import datetime as dt
import os
import shutil
import sys
import time

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
from egitim.ikili_veri import veri_koku, visdrone_yaml   # noqa: E402


def bekle_kadar(hedef):
    # Kısa adımlarla bekler: bilgisayar uykuya girip uyanırsa saat yeniden kontrol edilir
    while dt.datetime.now() < hedef:
        time.sleep(min(60, max(1, (hedef - dt.datetime.now()).total_seconds())))


def mola_ekle(model, gece_bas=23, gece_bit=9):
    """Gece duraklaması: her epoch bitiminde (ağırlıklar kaydedildikten sonra) saate bakar;
    gece_bas'ı geçtiyse yeni epoch'a başlamadan gece_bit'e kadar bekler."""

    def epoch_sonu(trainer):
        if trainer.stop:   # son epoch / erken durdurma: beklemeye gerek yok
            return
        simdi = dt.datetime.now()
        if not (simdi.hour >= gece_bas or simdi.hour < gece_bit):
            return
        hedef = simdi.replace(hour=gece_bit, minute=0, second=0, microsecond=0)
        if hedef <= simdi:
            hedef += dt.timedelta(days=1)
        print(f"[*] Gece molası: {simdi:%H:%M} -> {hedef:%d.%m %H:%M}", flush=True)
        bekle_kadar(hedef)
        print(f"[*] Eğitim sürüyor: {dt.datetime.now():%H:%M}", flush=True)

    model.add_callback("on_fit_epoch_end", epoch_sonu)


def main():
    p = argparse.ArgumentParser(description="Havadan araç tespiti eğitimi")
    p.add_argument("--veri", default="VisDrone.yaml",
                   help="data.yaml; varsayılan VisDrone (otomatik indirilir)")
    p.add_argument("--model", default=None,
                   help="Başlangıç ağırlıkları. Vars.: yolo26s.pt (COCO); --asama2'de modeller/arac.pt")
    p.add_argument("--epoch", type=int, default=None, help="Vars.: 50; --asama2'de 100")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=-1)
    p.add_argument("--cihaz", default="0")
    p.add_argument("--ad", default="arac")
    p.add_argument("--devam", action="store_true",
                   help="Yarıda kesilmiş eğitimi son tamamlanan epoch'tan sürdür (ayarlar aynı kalır)")
    p.add_argument("--asama2", action="store_true",
                   help="2. aşama hazır ayarları: 1. aşama modelinden (modeller/arac.pt) başla, "
                        "VisDrone_ikili (arac/insan), imgsz 1280, 100 epoch (erken durdurma 20), kosinüs, "
                        "mixup 0.1, döndürme yok, disk önbelleği, ad 'arac2'")
    p.add_argument("--fraction", type=float, default=1.0, help="Verinin bu kadarını kullan (deneme için)")
    p.add_argument("--workers", type=int, default=None,
                   help="Görüntü hazırlama iş parçacığı sayısı (vars. 8); --devam ile de verilebilir")
    p.add_argument("--onbellek", default=None, choices=["disk", "ram"],
                   help="Görüntü önbelleği (veri yükleme darboğazını azaltır); --devam ile de verilebilir")
    p.add_argument("--mola", action="store_true",
                   help="Gece duraklaması: 23:00'ten sonra epoch bitince 09:00'a kadar bekle")
    a = p.parse_args()

    from ultralytics import YOLO
    if not a.asama2:
        a.model = a.model or "yolo26s.pt"
        a.epoch = a.epoch or 50
    if a.veri == "VisDrone.yaml":
        a.veri = visdrone_yaml()
    ayar = dict(degrees=180.0, flipud=0.5, fliplr=0.5, scale=0.5, patience=20)
    if a.onbellek:
        ayar["cache"] = a.onbellek
    if a.asama2:
        # Arkadaşın yüksek skorlu modelinden çıkarılan dersler: önceden eğitilmiş kendi
        # modelinden sürdürmek, 1280 çözünürlük, kosinüs öğrenme hızı, mixup, disk önbelleği,
        # döndürme yok. Tepeden görüntüde dikey çevirme anlamlı olduğu için korunur.
        a.model = a.model or os.path.join(KOK, "modeller", "arac.pt")
        a.veri = os.path.join(veri_koku(), "VisDrone_ikili", "data.yaml")
        # batch açıkça verilir: AutoBatch 1280'de bu GPU'da yanlış ölçüp batch=1 seçti
        # (çok yavaş ve kararsız). batch=4 denendi: GPU belleği 8 GB'ın 7,6'sına çıktı,
        # uzun eğitimde taşma riski; 3 ile pay bırakılır (gradyan birikimi nbs=64 aynı).
        a.imgsz, a.ad, a.batch = 1280, "arac2", 3
        a.epoch = a.epoch or 100
        # Erken durdurma: mAP 20 epoch iyileşmezse durur, en iyi ağırlık saklanır
        ayar = dict(degrees=0.0, flipud=0.5, fliplr=0.5, scale=0.5, patience=20,
                    cos_lr=True, mixup=0.1, cache="disk", close_mosaic=10)
        for yol in (a.model, a.veri):
            if not os.path.exists(yol):
                raise SystemExit(f"[HATA] 2. aşama için gerekli dosya yok: {yol}")

    son = os.path.join(KOK, "egitim_kosulari", a.ad, "weights", "last.pt")
    if a.devam:
        if not os.path.exists(son):
            raise SystemExit(f"[HATA] Sürdürülecek eğitim yok: {son}")
        # Sürdürmede yalnızca bazı ayarlar değiştirilebilir (Ultralytics: batch, cache,
        # imgsz, device, workers, patience...). Veri yolu da açıkça verilir.
        ek = {}
        if a.batch > 0:
            ek["batch"] = a.batch
        if a.onbellek:
            ek["cache"] = a.onbellek
        if a.workers:
            ek["workers"] = a.workers
        if a.ad == "arac":
            ek["data"] = visdrone_yaml()
        elif a.ad == "arac2":
            ek["data"] = os.path.join(veri_koku(), "VisDrone_ikili", "data.yaml")
        print(f"[*] Eğitim kaldığı yerden sürdürülüyor: {son} {ek}")
        model = YOLO(son)
        if a.mola:
            mola_ekle(model)
        model.train(resume=True, **ek)
    else:
        print(f"[*] Eğitim: model={a.model} veri={a.veri} imgsz={a.imgsz} epoch={a.epoch} ad={a.ad} {ayar}")
        model = YOLO(a.model)
        if a.mola:
            mola_ekle(model)
        model.train(
            data=a.veri, epochs=a.epoch, imgsz=a.imgsz, batch=a.batch, device=a.cihaz,
            project=os.path.join(KOK, "egitim_kosulari"), name=a.ad, exist_ok=True,
            fraction=a.fraction, plots=True, **ayar,
        )
    en_iyi = os.path.join(KOK, "egitim_kosulari", a.ad, "weights", "best.pt")
    hedef = os.path.join(KOK, "modeller", f"{a.ad}.pt")
    os.makedirs(os.path.dirname(hedef), exist_ok=True)
    shutil.copy(en_iyi, hedef)
    print(f"[*] Model kaydedildi: {hedef}")


if __name__ == "__main__":
    main()
