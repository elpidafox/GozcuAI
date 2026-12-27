"""
.pt modelleri taşınabilir sürüm için ONNX'e çevirir (yarım hassasiyet, değişken girdi boyu).

Kullanım: python egitim/onnx_cevir.py [çıktı klasörü] [--tam]
Çıktı: <klasör>/<ad>.onnx ve sınıf adları için onnx_bilgi.json
"""
import json
import os
import sys

import torch
import torch.onnx._internal.onnx_proto_utils as opu
from ultralytics import YOLO

# 'onnx' paketi yalnızca özel onnxscript işlevi eklemek için gerekiyor; bu modellerde öyle işlev yok
opu._add_onnxscript_fn = lambda veri, _: veri

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELLER = ["modeller/arac.pt", "modeller/arac_mobese.pt", "modeller/kaza.pt", "modeller/kavga.pt",
            "modeller/kavga_gorunum.pt", "modeller/plaka.pt", "modeller/yaya_gecidi.pt",
            "modeller/yaya_gecidi_drone.pt", "modeller/refuj.pt", "modeller/yol.pt", "yolo26s.pt"]


def cevir(yol: str, hedef: str, yarim: bool) -> dict:
    m = YOLO(yol)
    ag = m.model.eval()
    bas = ag.model[-1]
    if hasattr(ag, "end2end"):
        ag.end2end = False          # predict ile aynı dal: ham kutular + NMS
    ag = ag.fuse()
    for p in ag.parameters():
        p.requires_grad_(False)
    for k in ag.modules():
        if type(k).__name__ in ("Classify", "Detect", "Segment", "Segment26"):
            k.export, k.dynamic, k.format = True, True, "onnx"
    boy = 256 if m.task == "classify" else 640
    x = torch.zeros(2, 3, boy, boy)
    if yarim:
        ag, x = ag.cuda().half(), x.cuda().half()
    ag(x)
    dinamik = {"x": {0: "b"}} if m.task == "classify" else {"x": {0: "b", 2: "h", 3: "w"}}
    adlar = ["y"]
    dinamik["y"] = {0: "b"} if m.task == "classify" else {0: "b", 2: "n"}
    if m.task == "segment":
        adlar.append("proto")
        dinamik["proto"] = {0: "b", 2: "ph", 3: "pw"}
    torch.onnx.export(ag, x, hedef, input_names=["x"], output_names=adlar, dynamic_axes=dinamik,
                      opset_version=17, do_constant_folding=True, dynamo=False)
    return {"task": m.task, "names": m.names}


if __name__ == "__main__":
    os.chdir(KOK)
    yerler = [a for a in sys.argv[1:] if not a.startswith("--")]
    klasor = yerler[0] if yerler else "cikti/onnx"
    os.makedirs(klasor, exist_ok=True)
    bilgi = {}
    for yol in MODELLER:
        ad = os.path.splitext(os.path.basename(yol))[0]
        hedef = os.path.join(klasor, ad + ".onnx")
        bilgi[ad] = cevir(yol, hedef, "--tam" not in sys.argv)
        print(f"{ad}: {os.path.getsize(hedef) / 1e6:.0f} MB", flush=True)
    with open(os.path.join(klasor, "onnx_bilgi.json"), "w", encoding="utf-8") as f:
        json.dump(bilgi, f, ensure_ascii=False)
