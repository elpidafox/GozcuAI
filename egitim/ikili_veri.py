"""
VisDrone'un 2 sınıflı (arac / insan) kopyasını oluşturur.

Sınıflar çalışma anındaki tabloyla birleştirilir (calistir.SINIF_ESLEME):
car+van+truck+bus+motor -> arac, pedestrian+people -> insan; bisiklet ve üç
tekerlekliler atılır. Görüntüler KOPYALANMAZ, sabit bağlantı (hardlink) ile
bağlanır: diskte ek yer kaplamaz. Yalnızca etiket dosyaları yeniden yazılır.

Kullanım:
    python egitim/ikili_veri.py               # <datasets>/VisDrone -> <datasets>/VisDrone_ikili
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import yaml

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
from calistir import SINIF_ESLEME   # noqa: E402

VISDRONE_ADLARI = ["pedestrian", "people", "bicycle", "car", "van", "truck",
                   "tricycle", "awning-tricycle", "bus", "motor"]
HEDEF = ["arac", "insan"]


def veri_koku() -> str:
    """
    VisDrone'un bulunduğu 'datasets' klasörü. Önce Ultralytics ayarı, sonra
    ~/datasets denenir; VisDrone/images/train içeren ilk klasör seçilir.
    (Ayar dosyası farklı ortamlarda farklı/eski olabildi: bir zamanlanmış görev eski
    bir proje klasörünü gösteren ayarı okudu ve veriyi oraya yeniden indirmeye kalktı.)
    """
    from ultralytics import settings
    adaylar = [settings["datasets_dir"], os.path.join(os.path.expanduser("~"), "datasets")]
    for aday in adaylar:
        if os.path.isdir(os.path.join(aday, "VisDrone", "images", "train")):
            return aday
    return settings["datasets_dir"]


def visdrone_yaml() -> str:
    """
    VisDrone için MUTLAK yollu bir data.yaml yazar ve yolunu döndürür.

    Ultralytics'in paketle gelen VisDrone.yaml'ı göreli yol kullanır ve veri yerini
    ayarlardan çözer; zamanlanmış görevle sürdürülen bir eğitimde bu, eski bir proje
    klasörüne çözülüp veri setini oraya yeniden indirmeye kalkıştı. Mutlak yolla bu
    olamaz. Veri seti yoksa paketteki yaml döndürülür (otomatik indirme için).
    """
    from ultralytics.utils import ROOT
    kok = os.path.join(veri_koku(), "VisDrone")
    if not os.path.isdir(os.path.join(kok, "images", "train")):
        return "VisDrone.yaml"
    with open(os.path.join(ROOT, "cfg", "datasets", "VisDrone.yaml"), encoding="utf-8") as f:
        veri = yaml.safe_load(f)
    veri.pop("download", None)
    veri["path"] = os.path.abspath(kok)
    hedef = os.path.join(kok, "visdrone_mutlak.yaml")
    with open(hedef, "w", encoding="utf-8") as f:
        yaml.safe_dump(veri, f, allow_unicode=True, sort_keys=False)
    return hedef


def _bagla(kaynak: str, hedef: str):
    if os.path.exists(hedef):
        return
    try:
        os.link(kaynak, hedef)
    except OSError:   # farklı sürücü vb.: kopyala
        shutil.copy2(kaynak, hedef)


def olustur(kaynak_kok: str, hedef_kok: str, bolumler=("train", "val")) -> dict:
    esle = {i: HEDEF.index(SINIF_ESLEME[a]) for i, a in enumerate(VISDRONE_ADLARI)
            if SINIF_ESLEME.get(a) in HEDEF}
    ist = {}
    for b in bolumler:
        g_k, e_k = os.path.join(kaynak_kok, "images", b), os.path.join(kaynak_kok, "labels", b)
        g_h, e_h = os.path.join(hedef_kok, "images", b), os.path.join(hedef_kok, "labels", b)
        os.makedirs(g_h, exist_ok=True)
        os.makedirs(e_h, exist_ok=True)
        n_g = n_e = n_atilan = 0
        for ad in os.listdir(g_k):
            _bagla(os.path.join(g_k, ad), os.path.join(g_h, ad))
            kok = os.path.splitext(ad)[0]
            satirlar = []
            yol = os.path.join(e_k, kok + ".txt")
            if os.path.exists(yol):
                for satir in open(yol):
                    p = satir.split()
                    if not p:
                        continue
                    k = int(p[0])
                    if k in esle:
                        satirlar.append(" ".join([str(esle[k])] + p[1:]))
                        n_e += 1
                    else:
                        n_atilan += 1
            with open(os.path.join(e_h, kok + ".txt"), "w") as f:
                f.write("\n".join(satirlar) + ("\n" if satirlar else ""))
            n_g += 1
        ist[b] = {"goruntu": n_g, "etiket": n_e, "atilan": n_atilan}
        # Eski önbellek varsa sil (etiketler değişti)
        onbellek = os.path.join(hedef_kok, "labels", b + ".cache")
        if os.path.exists(onbellek):
            os.remove(onbellek)
    with open(os.path.join(hedef_kok, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"path": os.path.abspath(hedef_kok), "train": "images/train", "val": "images/val",
                        "names": dict(enumerate(HEDEF))}, f, allow_unicode=True, sort_keys=False)
    return ist


def main():
    p = argparse.ArgumentParser(description="VisDrone'un 2 sınıflı (arac/insan) kopyası")
    p.add_argument("--kaynak", default=os.path.join(veri_koku(), "VisDrone"))
    p.add_argument("--hedef", default=os.path.join(veri_koku(), "VisDrone_ikili"))
    a = p.parse_args()
    ist = olustur(a.kaynak, a.hedef)
    print(f"[*] {a.hedef}: {ist}")
    print(f"[*] data.yaml: {os.path.join(a.hedef, 'data.yaml')}")


if __name__ == "__main__":
    main()
