"""
Hazır bir YOLO segmentasyon veri setini (ör. Roboflow Universe'ten fork'lanmış)
bizim sınıf adlarımıza çevirir.

    crosswalk -> yaya_gecidi   gibi eşlemeler; eşlemede olmayan sınıflar atılır.

Roboflow dışa aktarım düzeni beklenir:
    <kok>/data.yaml, <kok>/{train,valid,test}/{images,labels}

Neden her veri seti AYRI model? Yaya geçidi veri setindeki görüntülerde yollar da
vardır ama "yol" olarak etiketlenmemiştir. Bir yol veri setiyle birleştirilirse model
bu yolları "yol değil" diye öğrenir (eksik etiket çelişkisi). Bu yüzden her veri
seti kendi modelini eğitir; çalışma anında modeller birlikte kullanılır
(calistir.py --sahne-modeli a.pt b.pt).

Kullanım:
    python egitim/veri_hazirla.py --kaynak indirilen/crosswalk-1 --cikti veri/yaya_gecidi \
        --esleme crosswalk=yaya_gecidi
"""

from __future__ import annotations

import argparse
import os
import shutil

import yaml

BOLUMLER = ("train", "valid", "val", "test")
GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def sinif_adlari(veri_yaml: str) -> list[str]:
    with open(veri_yaml, encoding="utf-8") as f:
        adlar = yaml.safe_load(f)["names"]
    if isinstance(adlar, dict):
        return [adlar[k] for k in sorted(adlar, key=int)]
    return list(adlar)


def hazirla(kaynak_kok: str, cikti_kok: str, esleme: dict[str, str]) -> dict:
    """
    Veri setini sınıf eşlemesiyle yeniden yazar. Döndürür: istatistik sözlüğü.
    esleme: {kaynak sınıf adı: hedef sınıf adı}. Eşlenmeyen sınıflar atılır.
    """
    kaynak_adlar = sinif_adlari(os.path.join(kaynak_kok, "data.yaml"))
    eksik = [k for k in esleme if k not in kaynak_adlar]
    if eksik:
        raise ValueError(f"Veri setinde olmayan sınıf(lar): {eksik}. Mevcut: {kaynak_adlar}")
    hedef_adlar = list(dict.fromkeys(esleme.values()))
    id_esleme = {kaynak_adlar.index(k): hedef_adlar.index(v) for k, v in esleme.items()}

    ist = {"goruntu": 0, "etiket": 0, "atilan_etiket": 0, "bos_goruntu": 0, "bolumler": {}}
    yazilan_bolumler = {}
    for bolum in BOLUMLER:
        g_dir = os.path.join(kaynak_kok, bolum, "images")
        e_dir = os.path.join(kaynak_kok, bolum, "labels")
        if not os.path.isdir(g_dir):
            continue
        hedef_bolum = "valid" if bolum == "val" else bolum
        cg = os.path.join(cikti_kok, hedef_bolum, "images")
        ce = os.path.join(cikti_kok, hedef_bolum, "labels")
        os.makedirs(cg, exist_ok=True)
        os.makedirs(ce, exist_ok=True)
        n = 0
        for ad in sorted(os.listdir(g_dir)):
            if not ad.lower().endswith(GORUNTU_UZANTILARI):
                continue
            kok = os.path.splitext(ad)[0]
            satirlar = []
            etiket_yolu = os.path.join(e_dir, kok + ".txt")
            if os.path.exists(etiket_yolu):
                with open(etiket_yolu, encoding="utf-8") as f:
                    for satir in f:
                        p = satir.split()
                        if not p:
                            continue
                        k = int(p[0])
                        if k in id_esleme:
                            satirlar.append(" ".join([str(id_esleme[k])] + p[1:]))
                            ist["etiket"] += 1
                        else:
                            ist["atilan_etiket"] += 1
            shutil.copy2(os.path.join(g_dir, ad), os.path.join(cg, ad))
            with open(os.path.join(ce, kok + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(satirlar) + ("\n" if satirlar else ""))
            ist["goruntu"] += 1
            ist["bos_goruntu"] += not satirlar
            n += 1
        ist["bolumler"][hedef_bolum] = ist["bolumler"].get(hedef_bolum, 0) + n
        yazilan_bolumler[hedef_bolum] = True

    if "train" not in yazilan_bolumler:
        raise ValueError(f"{kaynak_kok} içinde train/images bulunamadı")
    veri = {"path": os.path.abspath(cikti_kok), "train": "train/images",
            "val": "valid/images" if "valid" in yazilan_bolumler else "train/images",
            "names": {i: a for i, a in enumerate(hedef_adlar)}}
    if "test" in yazilan_bolumler:
        veri["test"] = "test/images"
    with open(os.path.join(cikti_kok, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(veri, f, allow_unicode=True, sort_keys=False)
    ist["siniflar"] = hedef_adlar
    return ist


def main():
    p = argparse.ArgumentParser(description="Hazır YOLO-seg veri setini sınıf eşlemesiyle hazırlar")
    p.add_argument("--kaynak", required=True, help="İndirilen veri seti klasörü (data.yaml içeren)")
    p.add_argument("--cikti", required=True)
    p.add_argument("--esleme", nargs="+", required=True, help="kaynak=hedef, ör. crosswalk=yaya_gecidi")
    a = p.parse_args()
    esleme = dict(e.split("=", 1) for e in a.esleme)
    ist = hazirla(a.kaynak, a.cikti, esleme)
    print(f"[*] {ist['goruntu']} görüntü, {ist['etiket']} etiket ({ist['atilan_etiket']} atıldı), "
          f"{ist['bos_goruntu']} etiketsiz görüntü | bölümler: {ist['bolumler']} | sınıflar: {ist['siniflar']}")


if __name__ == "__main__":
    main()
