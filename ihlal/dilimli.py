"""
Dilimli tespit (SAHI yöntemi: Slicing Aided Hyper Inference).

Drone görüntüsünde araç ve yayalar çok küçüktür; model tüm kareyi tek seferde
küçülterek gördüğünde minik nesneleri kaçırır. Bu yöntemde:
  1. Kare, üst üste binen dilimlere bölünür (ör. 640 px, %20 örtüşme).
  2. Her dilim modele ayrı ve BÜYÜTÜLMÜŞ olarak verilir -> küçük nesneler büyür.
  3. Büyük nesneler için tüm kare de bir kez işlenir.
  4. Dilim kutuları karenin koordinatlarına taşınır. Bir dilimin iç kenarına değen
     kutu (nesne o dilimde kesik görünüyor) atılır; örtüşme sayesinde nesne komşu
     dilimde bütün olarak bulunur.
  5. Tekrarlanan kutular sınıf bazında NMS ile teke indirilir.

Ek bağımlılık yok (sahi paketi OpenCV sürümünü değiştirmeye kalkıyor).

Dönen nesne Ultralytics sonucuna benzer: .boxes.xyxy / .conf / .cls (.cpu().numpy()
desteklenir) ve .orig_shape; böylece mevcut kod değişmeden kullanır.
"""

from __future__ import annotations

import numpy as np

from .cikarim import Sonuc, kutulu_sonuc, nms


def dilim_pencereleri(h: int, w: int, dilim: int, ortusme: float) -> list[tuple[int, int, int, int]]:
    """Kareyi kaplayan (x0, y0, x1, y1) dilimleri; son dilimler kenara hizalanır."""
    adim = max(1, int(dilim * (1 - ortusme)))

    def eksen(n):
        if n <= dilim:
            return [0]
        bas = list(range(0, n - dilim, adim))
        return bas + [n - dilim]

    return [(x, y, min(x + dilim, w), min(y + dilim, h)) for y in eksen(h) for x in eksen(w)]


def dilimli_tespit(model, kare: np.ndarray, *, dilim: int = 640, ortusme: float = 0.2,
                   dilim_imgsz: int = 640, tam_imgsz: int | None = 1280, conf: float = 0.15,
                   classes=None, device="0", half: bool = True, nms_iou: float = 0.5,
                   kenar_px: int = 3, batch: int = 8, max_det: int = 1000) -> Sonuc:
    h, w = kare.shape[:2]
    kutular, guvenler, siniflar = [], [], []

    pencereler = dilim_pencereleri(h, w, dilim, ortusme)
    for i in range(0, len(pencereler), batch):
        grup = pencereler[i:i + batch]
        kirpintilar = [kare[y0:y1, x0:x1] for x0, y0, x1, y1 in grup]
        sonuclar = model.predict(kirpintilar, imgsz=dilim_imgsz, conf=conf, classes=classes,
                                 device=device, half=half, max_det=max_det, verbose=False)
        for (x0, y0, x1, y1), r in zip(grup, sonuclar):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy().copy()
            # Dilimin İÇ kenarına (karenin kenarı olmayan) değen kutu: nesne kesik -> at
            kesik = np.zeros(len(b), bool)
            if x0 > 0:
                kesik |= b[:, 0] <= kenar_px
            if y0 > 0:
                kesik |= b[:, 1] <= kenar_px
            if x1 < w:
                kesik |= b[:, 2] >= (x1 - x0) - kenar_px
            if y1 < h:
                kesik |= b[:, 3] >= (y1 - y0) - kenar_px
            tut = ~kesik
            b = b[tut] + [x0, y0, x0, y0]
            kutular.append(b)
            guvenler.append(r.boxes.conf.cpu().numpy()[tut])
            siniflar.append(r.boxes.cls.cpu().numpy()[tut])

    if tam_imgsz:
        r = model.predict(kare, imgsz=tam_imgsz, conf=conf, classes=classes, device=device,
                          half=half, max_det=max_det, verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            kutular.append(r.boxes.xyxy.cpu().numpy())
            guvenler.append(r.boxes.conf.cpu().numpy())
            siniflar.append(r.boxes.cls.cpu().numpy())

    if not kutular or sum(len(k) for k in kutular) == 0:
        return kutulu_sonuc((h, w))
    b = np.concatenate(kutular).astype(np.float32)
    c = np.concatenate(guvenler).astype(np.float32)
    s = np.concatenate(siniflar).astype(np.float32)
    kalan = nms(b, c, s, nms_iou)[:max_det]
    return kutulu_sonuc((h, w), b[kalan], c[kalan], s[kalan])
