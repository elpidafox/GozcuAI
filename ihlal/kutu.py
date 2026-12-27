"""Kutu (x1, y1, x2, y2) hesapları."""

from __future__ import annotations


def kesisim(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a, b) -> float:
    i = kesisim(a, b)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def en_cok_ortusen(kutular: dict, kutu):
    """kutular: {no: kutu}. Döner: (kutuyla en çok örtüşenin numarası, IoU'su)."""
    no = max(kutular, key=lambda i: iou(kutular[i], kutu))
    return no, iou(kutular[no], kutu)


def bolgedekiler(kutular: dict, bolge, oran: float = 0.3) -> dict:
    """Alanının en az `oran` kadarı bölgenin içinde kalan kutular."""
    return {i: k for i, k in kutular.items() if kesisim(k, bolge) > oran * (k[2] - k[0]) * (k[3] - k[1])}
