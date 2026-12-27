"""
Yukarıdan çekilmiş görüntülerde yaya geçidini OTOMATİK etiketler (elle etiket yok).

Yaya geçidi modeli (yerden çekilmiş verilerle eğitildi) alan önerir; alan ancak
içinde zebra deseni de bulunursa (ihlal/zebra.py) etiket olur. İki bağımsız
yöntemin ikisi de "geçit" dediği için etiketler güvenilir; sonuç drone'a özel
yaya geçidi modeli eğitmek için kullanılır.

Kullanım:
    python egitim/oto_etiket_gecit.py --kaynak veri/kavsak_ham/train/images --cikti veri/gecit_ustten
Çıktı: <cikti>/images, <cikti>/labels (YOLO segmentasyon, sınıf 0 = yaya_gecidi)
"""

import argparse
import os
import shutil
import sys

import cv2
import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
from ihlal.sahne import _buyut      # noqa: E402
from ihlal.zebra import zebra_bul   # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Yukarıdan görüntülerde yaya geçidi oto-etiketi")
    p.add_argument("--kaynak", required=True, help="Görüntü klasörü")
    p.add_argument("--cikti", required=True)
    p.add_argument("--model", default=os.path.join(KOK, "modeller", "yaya_gecidi.pt"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--genislet", type=float, default=1.0,
                   help="Önerilen alan bu kat büyütülerek aranır (model geçidin yarısını çizebiliyor)")
    p.add_argument("--max-alan", type=float, default=0.04,
                   help="Görüntünün bu oranından büyük 'geçit' etiketlenmez (köprü korkuluğu vb.)")
    p.add_argument("--onek", default="", help="Çıktı dosya adlarının başına (farklı kaynaklar çakışmasın)")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--bos-oran", type=float, default=0.2,
                   help="Geçitsiz görüntülerin en çok bu oranı negatif örnek olarak eklenir")
    a = p.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.model)
    os.makedirs(os.path.join(a.cikti, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.cikti, "labels"), exist_ok=True)

    adlar = sorted(f for f in os.listdir(a.kaynak) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    etiketli = bos = onerilen = kabul = 0
    bos_sinir = int(len(adlar) * a.bos_oran)
    for ad in adlar:
        yol = os.path.join(a.kaynak, ad)
        kare = cv2.imread(yol)
        if kare is None:
            continue
        h, w = kare.shape[:2]
        r = model.predict(kare, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        satirlar, bulunan = [], []
        if r.masks is not None:
            for cokgen in r.masks.xy:
                onerilen += 1
                if len(cokgen) < 3:
                    continue
                # Etiket, modelin dağınık alanı değil bulunan çubukları saran sınırdır
                _, gercekler = zebra_bul(kare, _buyut(cokgen, a.genislet))
                for g in gercekler or []:
                    if cv2.contourArea(g.astype(np.float32)) > a.max_alan * w * h:
                        continue
                    m = g.mean(0)
                    if any(cv2.pointPolygonTest(o.astype(np.float32), (float(m[0]), float(m[1])), False) >= 0
                           for o in bulunan):
                        continue   # büyütülen komşu alanlar aynı geçidi yeniden bulabilir
                    bulunan.append(g)
                    kabul += 1
                    nok = (g / [w, h]).clip(0, 1).reshape(-1)
                    satirlar.append("0 " + " ".join(f"{v:.6f}" for v in nok))
        # Modelin bir şey önerdiği ama doğrulanmayan görüntü belirsizdir: atlanır.
        # Hiç öneri olmayan görüntüler sınırlı sayıda negatif örnek olur.
        oneri_vardi = r.masks is not None and len(r.masks) > 0
        if not satirlar and (oneri_vardi or bos >= bos_sinir):
            continue
        if not satirlar:
            bos += 1
        else:
            etiketli += 1
        shutil.copy(yol, os.path.join(a.cikti, "images", a.onek + ad))
        with open(os.path.join(a.cikti, "labels", a.onek + os.path.splitext(ad)[0] + ".txt"), "w") as f:
            f.write("\n".join(satirlar))
    print(f"[*] {len(adlar)} görüntü: {etiketli} etiketli, {bos} negatif; "
          f"{onerilen} öneriden {kabul} doğrulandı")


if __name__ == "__main__":
    main()
