"""DirectML aynı anda iki modeli kaldırmıyor: ekran kartı çağrıları üst üste binmemeli."""
import threading
import time

import numpy as np

from ihlal.cikarim import OnnxModel


class SahteOturum:
    icerde = 0
    en_cok = 0

    def run(self, _, girdi):
        SahteOturum.icerde += 1
        SahteOturum.en_cok = max(SahteOturum.en_cok, SahteOturum.icerde)
        time.sleep(.01)
        SahteOturum.icerde -= 1
        return [np.ones((1, 2), np.float32)]


def _model():
    m = OnnxModel.__new__(OnnxModel)
    m.oturum, m.task, m.names = SahteOturum(), "classify", {0: "a", 1: "b"}
    m._girdi, m._tip = "x", np.float32
    m._dml = {"oturumlar": {(32, 32): m.oturum}}
    return m


def test_iki_model_ayni_anda_calismaz():
    kare = np.zeros((32, 32, 3), np.uint8)
    isler = [threading.Thread(target=lambda m=_model(): [m.predict(kare, imgsz=32) for _ in range(5)]) for _ in range(4)]
    for i in isler:
        i.start()
    for i in isler:
        i.join()
    assert SahteOturum.en_cok == 1
