"""Aynı ONNX modellerinin üç donanımda süresi: işlemci, dahili Intel ekran kartı (DirectML), RTX (DirectML).
egitim/model_hiz.py ile aynı kare ve girdi boyları; 10 ısınma + 100 ölçüm, ortanca ms.
  PYTHONPATH=cikti/ort_dml GOZCU_ONNX_KLASOR=cikti/onnx python egitim/donanim_hiz.py videolar/mobese/montreal_pieix.webm cikti/donanim_hiz.json
"""
import json, os, sys, time
import cv2, numpy as np
import onnxruntime as ort

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
from ihlal import cikarim

ONNX = os.path.join(KOK, "cikti", "onnx")
c = cv2.VideoCapture(os.path.join(KOK, sys.argv[1]))
c.set(cv2.CAP_PROP_POS_FRAMES, 300)
_, f = c.read()
k = cv2.resize(f, (256, 256))

ISLER = [  # ad, model, çağrı
    ("MOBESE araç/insan tespiti (1280)", "arac_mobese", lambda m: m.predict(f, imgsz=1280, conf=0.25)),
    ("COCO araç tespiti (1280)", "yolo26s", lambda m: m.predict(f, imgsz=1280, conf=0.25)),
    ("COCO kişi/araç, kavga/kaza adayları (640)", "yolo26s", lambda m: m.predict(f, imgsz=640, conf=0.15)),
    ("Plaka tespiti (640)", "plaka", lambda m: m.predict(f[:640, :640], imgsz=640)),
    ("Drone araç/insan, bir dilim (960)", "arac", lambda m: m.predict(f[:960, :960], imgsz=960)),
    ("Kavga hareket sınıflandırıcısı (4 bölge)", "kavga", lambda m: m.predict([k] * 4, imgsz=256)),
    ("Kavga görünüm sınıflandırıcısı (4 bölge)", "kavga_gorunum", lambda m: m.predict([k] * 4, imgsz=256)),
    ("Kaza bölge sınıflandırıcısı (4 bölge)", "kaza", lambda m: m.predict([k] * 4, imgsz=256)),
]

_asil = ort.InferenceSession
TERCIH = {"v": "high_performance"}


def _oturum(yol, ayar=None, providers=None, **kw):   # DirectML kart seçimi (dahili / harici)
    if providers:
        providers = [(p[0], {**p[1], "performance_preference": TERCIH["v"]})
                     if isinstance(p, tuple) and p[0] == "DmlExecutionProvider" else p for p in providers]
    return _asil(yol, ayar, providers=providers, **kw)


ort.InferenceSession = _oturum


def olc(fn, n=100, isinma=10):
    for _ in range(isinma):
        fn()
    s = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        s.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(s)), 1), round(float(np.percentile(s, 95)), 1)


sonuc = {}
for yol_ad, islemci, tercih in (("islemci", "1", None), ("dahili", "0", "minimum_power"), ("rtx", "0", "high_performance")):
    os.environ["GOZCU_ISLEMCI"] = islemci
    if tercih:
        TERCIH["v"] = tercih
    modeller = {}
    for ad, dosya, fn in ISLER:
        m = modeller.get(dosya) or cikarim.OnnxModel(os.path.join(ONNX, dosya + ".onnx"))
        modeller[dosya] = m
        sonuc.setdefault(ad, {})[yol_ad] = olc(lambda: fn(m))
        print(yol_ad, ad, sonuc[ad][yol_ad], flush=True)
json.dump(sonuc, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
