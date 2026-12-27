"""
Araç/insan tespit modelini değerlendirir ve rapor yazar.

İki ölçüm yapılır:
  1. VisDrone'un kendi 10 sınıfıyla (Ultralytics'in standart doğrulaması)
  2. BİZİM SİSTEMİN KULLANDIĞI 2 SINIFLA: arac / insan
     Model sınıfları çalışma anındakiyle aynı tabloyla birleştirilir
     (calistir.SINIF_ESLEME: car+van+truck+bus+motor -> arac, pedestrian+people -> insan).
     Sistemin hiç kullanmadığı sınıflar (bisiklet, üç tekerlekli) hem tahminden hem
     gerçek etiketlerden çıkarılır. Birleşen sınıflarda aynı nesneye düşen çift
     tahminler (ör. hem "car" hem "van") sınıf içi NMS ile teke indirilir.
     Ölçüt COCO yöntemi: AP50 ve AP50-95 (101 duyarlılık seviyesi). Not: Ultralytics'in
     kendi doğrulaması doğrusal enterpolasyon kullanır ve biraz daha yüksek çıkabilir.

Rapor: <cikti>/RAPOR.md ve rapor.json

Kullanım:
    python egitim/degerlendir.py                      # modeller/arac.pt, VisDrone doğrulama seti
    python egitim/degerlendir.py --sinir 50           # hızlı deneme (ilk 50 görüntü)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
from calistir import SINIF_ESLEME   # noqa: E402

HEDEF = ("arac", "insan")
IOU_ESIKLERI = np.linspace(0.5, 0.95, 10)


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N,4) x (M,4) xyxy -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kes / np.maximum(alan_a[:, None] + alan_b[None, :] - kes, 1e-9)


def _eslestir(tahmin_kutu, tahmin_sinif, tahmin_guven, gt_kutu, gt_sinif) -> np.ndarray:
    """Her tahmin ve her IoU eşiği için doğru mu (TP): (N, 10) bool. Güveni yüksekten açgözlü."""
    tp = np.zeros((len(tahmin_kutu), len(IOU_ESIKLERI)), bool)
    if len(tahmin_kutu) == 0 or len(gt_kutu) == 0:
        return tp
    iou = _iou(tahmin_kutu, gt_kutu)
    iou[tahmin_sinif[:, None] != gt_sinif[None, :]] = 0
    sira = np.argsort(-tahmin_guven)
    for k, esik in enumerate(IOU_ESIKLERI):
        kullanildi = np.zeros(len(gt_kutu), bool)
        for i in sira:
            adaylar = np.where((iou[i] >= esik) & ~kullanildi)[0]
            if len(adaylar):
                j = adaylar[np.argmax(iou[i, adaylar])]
                kullanildi[j] = True
                tp[i, k] = True
    return tp


def _ap(tp: np.ndarray, guven: np.ndarray, n_gt: int):
    """Tek sınıf: (AP per IoU eşiği (10,), en iyi F1'deki P, R, güven eşiği)."""
    if n_gt == 0 or len(tp) == 0:
        return np.zeros(len(IOU_ESIKLERI)), 0.0, 0.0, 0.0
    sira = np.argsort(-guven)
    tp, guven = tp[sira], guven[sira]
    ctp = np.cumsum(tp, axis=0)
    cfp = np.cumsum(~tp, axis=0)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    # COCO yöntemi: 101 duyarlılık seviyesinin her birinde, o seviyeye ULAŞILAN
    # noktalardaki en yüksek kesinlik; ulaşılamayan seviyeler 0. (Doğrusal
    # enterpolasyon, en yüksek duyarlılıktan 1'e doğru sahte alan ekler.)
    ap = np.zeros(len(IOU_ESIKLERI))
    noktalar = np.linspace(0, 1, 101)
    for k in range(len(IOU_ESIKLERI)):
        r, p = recall[:, k], precision[:, k]
        zarf = np.flip(np.maximum.accumulate(np.flip(p)))   # sağdaki en yüksek kesinlik
        idx = np.searchsorted(r, noktalar, side="left")
        ap[k] = float(np.where(idx < len(r), zarf[np.minimum(idx, len(r) - 1)], 0.0).mean())
    f1 = 2 * precision[:, 0] * recall[:, 0] / np.maximum(precision[:, 0] + recall[:, 0], 1e-9)
    i = int(np.argmax(f1))
    return ap, float(precision[i, 0]), float(recall[i, 0]), float(guven[i])


def iki_sinif_degerlendir(model, goruntu_dir: str, etiket_dir: str, imgsz: int, cihaz: str,
                          sinir: int | None = None, nms_iou: float = 0.6,
                          veri_adlari: list[str] | None = None, dilim: int = 0,
                          dilim_imgsz: int = 640, ortusme: float = 0.2) -> dict:
    """
    veri_adlari: etiket dosyalarındaki sınıf numaralarının adları (veri setinin kendi
    sırası). Tahminler MODELİN, gerçek etiketler VERİ SETİNİN adlarıyla eşlenir: ikisi
    farklı sırada olabilir (ör. 2 sınıflı model, 10 sınıflı VisDrone etiketleri).
    dilim > 0: SAHI yöntemiyle dilimli tespit (ihlal/dilimli.py); dilim boyutu px.
    """
    import cv2
    import torch
    from torchvision.ops import batched_nms

    esle = {int(i): SINIF_ESLEME.get(str(a).lower()) for i, a in model.names.items()}
    if veri_adlari is None:
        from egitim.ikili_veri import VISDRONE_ADLARI
        veri_adlari = VISDRONE_ADLARI
    gt_esle = {i: SINIF_ESLEME.get(str(a).lower()) for i, a in enumerate(veri_adlari)}
    hedef_id = {s: k for k, s in enumerate(HEDEF)}
    adlar = sorted(f for f in os.listdir(goruntu_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if sinir:
        adlar = adlar[:sinir]

    tum_tp, tum_guven, tum_sinif, gt_sayisi = [], [], [], np.zeros(len(HEDEF), int)
    for ad in adlar:
        yol = os.path.join(goruntu_dir, ad)
        if dilim:
            from ihlal.dilimli import dilimli_tespit
            from ihlal.goruntu import oku
            r = dilimli_tespit(model, oku(yol), dilim=dilim, ortusme=ortusme, dilim_imgsz=dilim_imgsz,
                               tam_imgsz=imgsz, conf=0.001, device=cihaz, half=(cihaz != "cpu"),
                               nms_iou=nms_iou)
        else:
            r = model.predict(yol, conf=0.001, imgsz=imgsz, device=cihaz, half=(cihaz != "cpu"),
                              max_det=1000, verbose=False)[0]
        h, w = r.orig_shape
        # Tahminler: sınıf eşle, kullanılmayanları at, birleşen sınıfta çiftleri teke indir
        kutu = r.boxes.xyxy.cpu().numpy()
        guven = r.boxes.conf.cpu().numpy()
        sinif = np.array([hedef_id.get(esle.get(int(c)), -1) for c in r.boxes.cls.cpu().numpy()], int)
        m = sinif >= 0
        kutu, guven, sinif = kutu[m], guven[m], sinif[m]
        if len(kutu):
            kalan = batched_nms(torch.from_numpy(kutu).float(), torch.from_numpy(guven).float(),
                                torch.from_numpy(sinif), nms_iou).numpy()
            kutu, guven, sinif = kutu[kalan], guven[kalan], sinif[kalan]
        # Gerçek etiketler (YOLO: sınıf xc yc w h, normalize)
        gt_kutu, gt_sinif = [], []
        etiket = os.path.join(etiket_dir, os.path.splitext(ad)[0] + ".txt")
        if os.path.exists(etiket):
            for satir in open(etiket):
                p = satir.split()
                if len(p) < 5:
                    continue
                s = hedef_id.get(gt_esle.get(int(p[0])), -1)
                if s < 0:
                    continue
                xc, yc, bw, bh = (float(v) for v in p[1:5])
                gt_kutu.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
                gt_sinif.append(s)
        gt_kutu, gt_sinif = np.array(gt_kutu).reshape(-1, 4), np.array(gt_sinif, int)
        for s in gt_sinif:
            gt_sayisi[s] += 1
        tum_tp.append(_eslestir(kutu, sinif, guven, gt_kutu, gt_sinif))
        tum_guven.append(guven)
        tum_sinif.append(sinif)

    tp = np.concatenate(tum_tp) if tum_tp else np.zeros((0, 10), bool)
    guven = np.concatenate(tum_guven) if tum_guven else np.zeros(0)
    sinif = np.concatenate(tum_sinif) if tum_sinif else np.zeros(0, int)
    sonuc = {"goruntu": len(adlar), "siniflar": {}}
    for s, k in hedef_id.items():
        m = sinif == k
        ap, p, rc, esik = _ap(tp[m], guven[m], int(gt_sayisi[k]))
        sonuc["siniflar"][s] = {"nesne": int(gt_sayisi[k]), "mAP50": float(ap[0]), "mAP50_95": float(ap.mean()),
                                "kesinlik": p, "duyarlilik": rc, "en_iyi_esik": esik}
    sonuc["ortalama_mAP50"] = float(np.mean([v["mAP50"] for v in sonuc["siniflar"].values()]))
    sonuc["ortalama_mAP50_95"] = float(np.mean([v["mAP50_95"] for v in sonuc["siniflar"].values()]))
    return sonuc


def on_sinif_degerlendir(model, imgsz: int, cihaz: str) -> dict:
    from egitim.ikili_veri import visdrone_yaml
    m = model.val(data=visdrone_yaml(), imgsz=imgsz, batch=8, device=cihaz, half=(cihaz != "cpu"),
                  plots=False, verbose=False)
    b = m.box
    sinif_ap50 = {}
    try:
        for idx, ap50 in zip(b.ap_class_index, b.ap50):
            sinif_ap50[model.names[int(idx)]] = float(ap50)
    except Exception:
        pass
    return {"mAP50": float(b.map50), "mAP50_95": float(b.map), "kesinlik": float(b.mp),
            "duyarlilik": float(b.mr), "sinif_mAP50": sinif_ap50}


def egitim_ozeti(kosu_dir: str) -> dict:
    yol = os.path.join(kosu_dir, "results.csv")
    if not os.path.exists(yol):
        return {}
    satirlar = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(yol))]
    en = max(satirlar, key=lambda r: float(r["metrics/mAP50(B)"]))
    # Not: results.csv'deki "time" eğitim sürdürüldüğünde sıfırlandığı için toplam süre yazılmaz
    return {"tamamlanan_epoch": len(satirlar), "en_iyi_epoch": int(float(en["epoch"])),
            "en_iyi_mAP50": float(en["metrics/mAP50(B)"])}


def rapor_yaz(cikti: str, model_yolu: str, ozet: dict, on: dict | None, iki: dict, sure_s: float):
    os.makedirs(cikti, exist_ok=True)
    with open(os.path.join(cikti, "rapor.json"), "w", encoding="utf-8") as f:
        json.dump({"model": model_yolu, "egitim": ozet, "on_sinif": on, "iki_sinif": iki}, f,
                  ensure_ascii=False, indent=2)
    yuzde = lambda x: f"%{100 * x:.1f}"   # noqa: E731
    s = [f"# Araç/İnsan Modeli Değerlendirme Raporu", "",
         f"- Tarih: {time.strftime('%d.%m.%Y %H:%M')}", f"- Model: `{model_yolu}`",
         f"- Doğrulama: VisDrone2019-DET-val, {iki['goruntu']} görüntü (eğitimde kullanılmadı)",
         f"- Değerlendirme süresi: {sure_s / 60:.1f} dk"]
    if iki.get("dilim"):
        d = iki["dilim"]
        s.append(f"- Dilimli tespit (SAHI): {d['dilim']} px dilim, %{100 * d['ortusme']:.0f} örtüşme, "
                 f"dilim girdi boyutu {d['dilim_imgsz']} + tüm kare")
    if ozet:
        s += [f"- Eğitim: {ozet['tamamlanan_epoch']} epoch; en iyi epoch {ozet['en_iyi_epoch']}"]
    s += ["", "## Sistemin kullandığı 2 sınıf (asıl sonuç)", "",
          "| Sınıf | Nesne sayısı | mAP50 | mAP50-95 | Kesinlik* | Duyarlılık* |", "|---|---|---|---|---|---|"]
    for ad, v in iki["siniflar"].items():
        s.append(f"| **{ad}** | {v['nesne']} | **{yuzde(v['mAP50'])}** | {yuzde(v['mAP50_95'])} | "
                 f"{yuzde(v['kesinlik'])} | {yuzde(v['duyarlilik'])} |")
    s.append(f"| **Ortalama** | | **{yuzde(iki['ortalama_mAP50'])}** | {yuzde(iki['ortalama_mAP50_95'])} | | |")
    s += ["", "\\* En iyi F1 noktasında (IoU 0,5).", ""]
    if on:
        s += ["## VisDrone'un kendi 10 sınıfı (karşılaştırma için)", "",
              f"mAP50 **{yuzde(on['mAP50'])}**, mAP50-95 {yuzde(on['mAP50_95'])}, "
              f"kesinlik {yuzde(on['kesinlik'])}, duyarlılık {yuzde(on['duyarlilik'])}", "",
              "| Sınıf | mAP50 |", "|---|---|"]
        s += [f"| {k} | {yuzde(v)} |" for k, v in sorted(on["sinif_mAP50"].items(), key=lambda x: -x[1])]
    with open(os.path.join(cikti, "RAPOR.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(s) + "\n")
    print("\n".join(s))


def main():
    p = argparse.ArgumentParser(description="Araç/insan modelini değerlendirir, rapor yazar")
    p.add_argument("--model", default=None, help="Vars.: modeller/arac.pt, yoksa egitim_kosulari/arac/weights/best.pt")
    p.add_argument("--kosu", default=os.path.join(KOK, "egitim_kosulari", "arac"), help="Eğitim klasörü")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--cihaz", default="0")
    p.add_argument("--sinir", type=int, default=None, help="Yalnızca ilk N görüntü (hızlı deneme)")
    p.add_argument("--on-sinif-atla", action="store_true", help="10 sınıflı standart doğrulamayı atla")
    p.add_argument("--dilim", type=int, default=0, help="SAHI dilimli tespit: dilim boyutu px (0: kapalı)")
    p.add_argument("--dilim-imgsz", type=int, default=640, help="Her dilimin modele verildiği boyut")
    p.add_argument("--ortusme", type=float, default=0.2, help="Dilimler arası örtüşme oranı")
    a = p.parse_args()

    from ultralytics import YOLO
    from egitim.ikili_veri import veri_koku
    model_yolu = a.model or next((m for m in (os.path.join(KOK, "modeller", "arac.pt"),
                                              os.path.join(a.kosu, "weights", "best.pt")) if os.path.exists(m)), None)
    if model_yolu is None:
        raise SystemExit("[HATA] Model bulunamadı")
    model = YOLO(model_yolu)
    veri = os.path.join(veri_koku(), "VisDrone")
    t0 = time.time()
    iki = iki_sinif_degerlendir(model, os.path.join(veri, "images", "val"), os.path.join(veri, "labels", "val"),
                                a.imgsz, a.cihaz, a.sinir, dilim=a.dilim, dilim_imgsz=a.dilim_imgsz,
                                ortusme=a.ortusme)
    iki["dilim"] = {"dilim": a.dilim, "dilim_imgsz": a.dilim_imgsz, "ortusme": a.ortusme} if a.dilim else None
    on = None if (a.on_sinif_atla or a.sinir or a.dilim) else on_sinif_degerlendir(model, a.imgsz, a.cihaz)
    rapor_yaz(a.kosu, model_yolu, egitim_ozeti(a.kosu), on, iki, time.time() - t0)


if __name__ == "__main__":
    main()
