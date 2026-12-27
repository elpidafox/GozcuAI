"""
Birden çok tespit modelinin sonucunu tek sonuçta birleştirir.

Neden: MOBESE modeli (UA-DETRAC, yüksekten bakış) yer seviyesinden çekilmiş
sabit kamerada yakın/büyük araçları kaçırıyor ya da parçalıyor (Montreal: otobüs
0,17-0,39 güvenle üç parça); hazır COCO YOLO26s aynı araçları 0,9 ile buluyor.
Yüksekten bakışta ise MOBESE modeli daha iyi. İkisinin birleşimi her iki açıda
çalışır.

Adımlar:
  1. Her modelin sınıfları ortak numaraya çevrilir (0: arac, 1: insan).
  2. Aynı nesnenin iki modeldeki kutuları sınıf bazında NMS ile teke iner.
  3. Parça kutular atılır: düşük güvenli ve büyük kısmı çok daha güvenli bir
     kutunun içinde kalan kutu (büyük aracın bir parçası).
"""

from __future__ import annotations

import numpy as np

from .cikarim import Sonuc, kutulu_sonuc, nms

ORTAK_SINIFLAR = {0: "arac", 1: "insan"}
_ORTAK_NO = {ad: no for no, ad in ORTAK_SINIFLAR.items()}


def parcalari_ele(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, *, max_guven: float = 0.5,
                  min_icerme: float = 0.8, min_fark: float = 0.3) -> np.ndarray:
    """Tutulacak kutuların maskesi. Güveni < max_guven olan, alanının en az min_icerme'si
    aynı sınıftan ve güveni en az min_fark daha yüksek bir kutunun içinde kalan kutu atılır."""
    n = len(xyxy)
    tut = np.ones(n, bool)
    if n < 2:
        return tut
    alan = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    for i in np.where(conf < max_guven)[0]:
        guclu = (cls == cls[i]) & (conf >= conf[i] + min_fark)
        if not guclu.any() or alan[i] <= 0:
            continue
        g = xyxy[guclu]
        en = np.minimum(g[:, 2], xyxy[i, 2]) - np.maximum(g[:, 0], xyxy[i, 0])
        boy = np.minimum(g[:, 3], xyxy[i, 3]) - np.maximum(g[:, 1], xyxy[i, 1])
        kesisim = np.clip(en, 0, None) * np.clip(boy, 0, None)
        if (kesisim / alan[i]).max() >= min_icerme:
            tut[i] = False
    return tut


def birlestir(sonuclar: list, sinif_haritalari: list[dict[int, str]], nms_iou: float = 0.5) -> Sonuc:
    """sonuclar[i]: Ultralytics benzeri sonuç; sinif_haritalari[i]: o modelin sınıf no -> 'arac'/'insan'."""
    orig = sonuclar[0].orig_shape
    kutular, guvenler, siniflar = [], [], []
    for sonuc, harita in zip(sonuclar, sinif_haritalari):
        k = sonuc.boxes
        if k is None or len(k) == 0:
            continue
        cls = k.cls.cpu().numpy()
        ortak = np.array([_ORTAK_NO.get(harita.get(int(c), ""), -1) for c in cls])
        sec = ortak >= 0
        kutular.append(np.asarray(k.xyxy.cpu().numpy(), np.float32)[sec])
        guvenler.append(np.asarray(k.conf.cpu().numpy(), np.float32)[sec])
        siniflar.append(ortak[sec].astype(np.float32))
    if not kutular or sum(len(k) for k in kutular) == 0:
        return kutulu_sonuc(orig)
    b, c, s = np.concatenate(kutular), np.concatenate(guvenler), np.concatenate(siniflar)
    kalan = nms(b, c, s, nms_iou)
    b, c, s = b[kalan], c[kalan], s[kalan]
    tut = parcalari_ele(b, c, s)
    return kutulu_sonuc(orig, b[tut], c[tut], s[tut])
