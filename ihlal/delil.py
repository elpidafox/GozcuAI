"""Delil bilgisi: hangi dosya, hangi sürüm, hangi ayar ve modellerle incelendi.

SHA-256 özeti dosyanın parmak izidir: dosyada tek bayt değişse özet değişir. Rapordaki özet, elde tutulan
videonun özetiyle aynıysa incelenen kaydın o video olduğu ve sonradan değişmediği gösterilir.
"""

from __future__ import annotations

import hashlib
import os

SURUM = "1.1.0"


def dosya_ozeti(yol: str) -> str:
    with open(yol, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def delil_bilgisi(video: str, video_adi: str, modeller: list[str], ayarlar: list[tuple[str, str]],
                  tarih: str) -> dict:
    """modeller: kullanılan model dosyaları; ayarlar: (ad, değer); tarih: analizin başladığı an (ISO)."""
    dosya = os.path.isfile(video)
    return {"dosya": video_adi, "boyut": os.path.getsize(video) if dosya else None,
            "sha256": dosya_ozeti(video) if dosya else None, "surum": SURUM, "tarih": tarih,
            "ayarlar": [list(x) for x in ayarlar],
            "modeller": [{"ad": os.path.basename(m), "sha256": dosya_ozeti(m)}
                         for m in sorted({os.path.abspath(m) for m in modeller if os.path.isfile(m)})]}
