"""
Model çalıştırma: geliştirme bilgisayarında Ultralytics (.pt), taşınabilir sürümde ONNX Runtime.

Taşınabilir exe'de torch/ultralytics yok (4,7 GB). Orada ONNX'e çevrilmiş modeller çalışır;
sınıf adları ve görev türü yanlarındaki onnx_bilgi.json içindedir. `model_yukle` hangisi varsa onu
döndürür; ikisinin de `predict` çağrısı ve sonuç nesnesi aynı biçimdedir.

Ön ve son işlem Ultralytics ile aynı: 32'nin katına dolgulu ölçekleme, sınıf bazında NMS (IoU 0,7).
Modeller egitim/onnx_cevir.py ile çevrilir.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading

import cv2
import numpy as np

ADIM = 32          # modelin en büyük adımı; girdi kenarları bunun katı olmalı
NMS_IOU = 0.7      # Ultralytics varsayılanı


class Dizi(np.ndarray):
    """Ultralytics tensörü gibi .cpu().numpy() zinciri destekleyen numpy dizisi."""

    def cpu(self):
        return self

    def numpy(self):
        return self.view(np.ndarray)


def nms(kutular: np.ndarray, guvenler: np.ndarray, siniflar: np.ndarray, iou: float) -> np.ndarray:
    """Sınıf bazında NMS. Kalan kutuların sıra numaraları, güveni yüksekten düşüğe."""
    if not len(kutular):
        return np.zeros(0, np.int64)
    b = kutular.astype(np.float64)
    b = b + siniflar.astype(np.float64)[:, None] * (b.max() - min(0.0, b.min()) + 1)   # sınıflar hiç kesişmesin
    sira = np.argsort(-guvenler, kind="stable")
    alan = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    kalan = []
    while len(sira):
        i, diger = sira[0], sira[1:]
        kalan.append(i)
        en = np.minimum(b[diger, 2], b[i, 2]) - np.maximum(b[diger, 0], b[i, 0])
        boy = np.minimum(b[diger, 3], b[i, 3]) - np.maximum(b[diger, 1], b[i, 1])
        kes = np.clip(en, 0, None) * np.clip(boy, 0, None)
        sira = diger[kes <= iou * (alan[diger] + alan[i] - kes)]
    return np.array(kalan, np.int64)


class Kutular:
    def __init__(self, d: np.ndarray):
        d = d.astype(np.float32)
        self.xyxy, self.conf, self.cls = (a.view(Dizi) for a in (d[:, :4], d[:, 4], d[:, 5]))

    def __len__(self):
        return len(self.xyxy)

# DirectML aynı anda iki modelin çalışmasını kaldırmıyor (süreç çöküyor). Araç tespiti ayrı iş parçacığında
# olduğu için ekran kartına giden çağrılar sıraya konur; görüntü hazırlama yine aynı anda yürür.
_EKRAN_KARTI = threading.Lock()


class _Olasilik:
    def __init__(self, p):
        self.data = p


class _Maskeler:
    def __init__(self, xy):
        self.xy = xy

    def __len__(self):
        return len(self.xy)


class Sonuc:
    def __init__(self, orig_shape, boxes=None, masks=None, probs=None):
        self.orig_shape, self.boxes, self.masks, self.probs = orig_shape, boxes, masks, probs


def kutulu_sonuc(orig_shape, xyxy=(), conf=(), cls=()) -> Sonuc:
    """Kutu, güven ve sınıf dizilerinden sonuç (dilimli tespit ve model birleştirme)."""
    return Sonuc(orig_shape, Kutular(np.column_stack([np.asarray(xyxy, np.float32).reshape(-1, 4), conf, cls])))


def _cerceve(h: int, w: int, hedef_h: int, hedef_w: int):
    """Oranı koruyan ölçekleme: yeni boy/en ve üst/sol dolgu."""
    r = min(hedef_h / h, hedef_w / w)
    yh, yw = round(h * r), round(w * r)
    return yh, yw, round((hedef_h - yh) / 2 - 0.1), round((hedef_w - yw) / 2 - 0.1)


def _girdi_boyu(goruntuler, imgsz: int) -> tuple[int, int]:
    """Hepsi aynı boydaysa en küçük dolgulu dikdörtgen, değilse kare."""
    imgsz = -(-imgsz // ADIM) * ADIM
    if len({g.shape for g in goruntuler}) > 1:
        return imgsz, imgsz
    h, w = goruntuler[0].shape[:2]
    r = min(imgsz / h, imgsz / w)
    yh, yw = round(h * r), round(w * r)
    return yh + (imgsz - yh) % ADIM, yw + (imgsz - yw) % ADIM


def _konturlari_birlestir(konturlar) -> np.ndarray:
    """Ayrı parçaları tek çokgende toplar: her parça dolaşılıp ilk parçanın başına dönülür."""
    if len(konturlar) == 1:
        return konturlar[0].reshape(-1, 2).astype(np.float32)
    bas = konturlar[0].reshape(-1, 2)[:1]
    yol = []
    for k in konturlar:
        k = k.reshape(-1, 2)
        yol += [k, k[:1], bas]
    return np.concatenate(yol).astype(np.float32)


class OnnxModel:
    """Ultralytics YOLO nesnesinin projede kullanılan bölümü, ONNX Runtime ile."""

    def __init__(self, yol: str):
        import onnxruntime as ort
        self.ckpt_path = yol
        with open(os.path.join(os.path.dirname(yol), "onnx_bilgi.json"), encoding="utf-8") as f:
            bilgi = json.load(f)[os.path.splitext(os.path.basename(yol))[0]]
        self.task = bilgi["task"]
        self.names = {int(k): v for k, v in bilgi["names"].items()}
        ayar = ort.SessionOptions()
        ayar.log_severity_level = 3
        # Birden çok model aynı anda yüklü: boşta bekleyen iş parçacıkları dönerek diğerinin
        # işlemcisini çalmasın (aksi hâlde her model 5 kat yavaşlıyor)
        ayar.add_session_config_entry("session.intra_op.allow_spinning", "0")
        ayar.intra_op_num_threads = int(os.environ.get("GOZCU_IS", 0)) or min(8, max(2, (os.cpu_count() or 4) // 2))
        self.oturum = None
        # DirectML: hangi marka olursa olsun ekran kartı; dizüstünde dahili kart yerine güçlüsü seçilir.
        # Bir oturum yalnızca ilk gördüğü girdi boyunu önbellekte tutar, her yeni boy ~0,2 s derleme
        # demek. Bu yüzden ekran kartında her girdi boyuna ayrı oturum açılır (ana kare dikdörtgen,
        # değişken boylu kesitler tek kare boya), toplu girdiler de birer birer verilir.
        self._dml = None
        if "DmlExecutionProvider" in ort.get_available_providers() and os.environ.get("GOZCU_ISLEMCI") != "1":
            ayar.enable_mem_pattern = False
            ayar.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            saglayici = [("DmlExecutionProvider", {"performance_preference": "high_performance"}), "CPUExecutionProvider"]
            try:
                with _EKRAN_KARTI:
                    self.oturum = ort.InferenceSession(yol, ayar, providers=saglayici)
                self._dml = {"yol": yol, "ayar": ayar, "saglayici": saglayici, "oturumlar": {}}
            except Exception:       # eski sürücü vb.: işlemciyle devam
                self.oturum = None
        if self.oturum is None:
            self.oturum = ort.InferenceSession(yol, ayar, providers=["CPUExecutionProvider"])
        g = self.oturum.get_inputs()[0]
        self._girdi, self._tip = g.name, np.float16 if "16" in g.type else np.float32

    def _oturum(self, boy: tuple):
        """Ekran kartında girdi boyuna ayrılmış oturum. İlk iki boy (ör. ana kare) ekran kartında; boyu
        sürekli değişen kesitler (plaka vb.) işlemcide, aynı girdiyle: sonuçlar işlemciyle aynı kalır."""
        if self._dml is None:
            return self.oturum
        o = self._dml["oturumlar"]
        if boy not in o:
            import onnxruntime as ort
            if len(o) >= 2:
                if "islemci" not in self._dml:
                    a = ort.SessionOptions()
                    a.log_severity_level = 3
                    a.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    a.intra_op_num_threads = self._dml["ayar"].intra_op_num_threads
                    self._dml["islemci"] = ort.InferenceSession(self._dml["yol"], a, providers=["CPUExecutionProvider"])
                return self._dml["islemci"]
            o[boy] = (self.oturum if not o else
                      ort.InferenceSession(self._dml["yol"], self._dml["ayar"], providers=self._dml["saglayici"]))
        return o[boy]

    def predict(self, kaynak, imgsz: int = 640, conf: float = 0.25, classes=None, max_det: int = 300, **_):
        goruntuler = list(kaynak) if isinstance(kaynak, (list, tuple)) else [kaynak]
        if self._dml is not None and len(goruntuler) > 1:
            return [s for g in goruntuler for s in self.predict(g, imgsz, conf, classes, max_det)]
        H, W = (imgsz, imgsz) if self.task == "classify" else _girdi_boyu(goruntuler, imgsz)
        x = np.full((len(goruntuler), H, W, 3), 0 if self.task == "classify" else 114, np.uint8)
        for k, g in enumerate(goruntuler):
            yh, yw, ust, sol = _cerceve(*g.shape[:2], H, W)
            x[k, ust:ust + yh, sol:sol + yw] = (
                g if g.shape[:2] == (yh, yw) else cv2.resize(g, (yw, yh), interpolation=cv2.INTER_LINEAR))
        x = np.ascontiguousarray(x[..., ::-1].transpose(0, 3, 1, 2)).astype(np.float32) / 255
        x = x.astype(self._tip)
        with _EKRAN_KARTI if self._dml is not None else contextlib.nullcontext():
            cikti = self._oturum((H, W)).run(None, {self._girdi: x})
        if self.task == "classify":
            return [Sonuc(g.shape[:2], probs=_Olasilik(p.astype(np.float32))) for g, p in zip(goruntuler, cikti[0])]
        nc = len(self.names)
        sonuclar = []
        for k, g in enumerate(goruntuler):
            d = self._kutu_sec(cikti[0][k], nc, conf, classes, max_det)
            maske = None
            if self.task == "segment":
                d, maske = self._maskeler(d, cikti[1][k], (H, W), g.shape[:2])
            d[:, :4] = self._geri(d[:, :4].reshape(-1, 2), (H, W), g.shape[:2]).reshape(-1, 4)
            sonuclar.append(Sonuc(g.shape[:2], Kutular(d[:, :6]), maske))
        return sonuclar

    @staticmethod
    def _kutu_sec(p, nc, conf, classes, max_det):
        """(4+nc+ek, N) ham çıktı -> (n, 6+ek): x1 y1 x2 y2 güven sınıf ek..."""
        guven = p[4:4 + nc].max(0)
        p = p[:, guven > conf].T.astype(np.float32)
        s = p[:, 4:4 + nc]
        cls = s.argmax(1) if len(s) else np.zeros(0, int)
        yari = p[:, 2:4] / 2
        d = np.concatenate([p[:, :2] - yari, p[:, :2] + yari, s.max(1, initial=0)[:, None],
                            cls[:, None].astype(np.float32), p[:, 4 + nc:]], 1)
        if classes is not None:
            d = d[np.isin(d[:, 5], list(classes))]
        return d[nms(d[:, :4], d[:, 4], d[:, 5], NMS_IOU)[:max_det]]

    @staticmethod
    def _geri(xy, girdi, orig):
        """Model girdisi koordinatından özgün görüntüye."""
        yh, yw, ust, sol = _cerceve(*orig, *girdi)
        c = (xy - [sol, ust]) / [yw / orig[1], yh / orig[0]]
        return np.clip(c, 0, [orig[1], orig[0]]).astype(np.float32)

    def _maskeler(self, d, proto, girdi, orig):
        H, W = girdi
        proto = proto.astype(np.float32)
        c, mh, mw = proto.shape
        xy, tut = [], []
        for k, (x1, y1, x2, y2) in enumerate(d[:, :4]):
            m = cv2.resize((d[k, 6:] @ proto.reshape(c, -1)).reshape(mh, mw), (W, H), interpolation=cv2.INTER_LINEAR)
            ic = np.zeros((H, W), np.uint8)
            sy, sx = slice(max(0, int(np.ceil(y1))), max(0, int(np.ceil(y2)))), slice(max(0, int(np.ceil(x1))), max(0, int(np.ceil(x2))))
            ic[sy, sx] = m[sy, sx] > 0
            konturlar = cv2.findContours(ic, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if konturlar:
                tut.append(k)
                xy.append(self._geri(_konturlari_birlestir(konturlar), girdi, orig))
        return d[tut], _Maskeler(xy)


def model_yukle(yol: str):
    """Dosyanın içeriğine göre yükler: taşınabilir sürümde aynı adlı .pt dosyalarının içi ONNX'tir,
    böylece projenin geri kalanı değişmeden çalışır. GOZCU_ONNX_KLASOR verilirse (geliştirme
    bilgisayarında sınama) o klasördeki <ad>.onnx kullanılır."""
    klasor = os.environ.get("GOZCU_ONNX_KLASOR")
    if klasor:
        return OnnxModel(os.path.join(klasor, os.path.splitext(os.path.basename(yol))[0] + ".onnx"))
    if os.path.exists(yol):
        with open(yol, "rb") as f:
            if f.read(2) != b"PK":      # torch dosyası bir zip arşividir
                return OnnxModel(yol)
    # Görüntüler bu bilgisayarda kalır: kütüphanenin kullanım bilgisi göndermesi, sürüm denetimi ve
    # kendiliğinden paket kurması kapatılır (içe aktarmadan önce ayarlanmalı)
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    LOGGER.setLevel("ERROR")      # her karede yinelenen kütüphane uyarıları işlem kaydını doldurmasın
    return YOLO(yol)
