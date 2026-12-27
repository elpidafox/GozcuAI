"""Olay listesi: bir analizin ya da bütün analizlerin olayları tek biçimde, süzgeç ve CSV (Excel) çıktısı.

Rapordaki olaylar.csv ile arayüzün Olaylar ekranı aynı satırları kullanır."""

from __future__ import annotations

import csv
import datetime as dt

from . import inceleme as inc
from .turler import uzun_ad

KARAR_ADLARI = {**inc.KARARLAR, "bekleyen": "İncelenmedi", "eklenen": "Kaçan olay"}


def olay_satirlari(s: dict, d: dict) -> list[dict]:
    """sonuc.json (s) ve inceleme (d) -> olaylar; önce programın buldukları, sonra görevlinin ekledikleri.
    an: olayın gerçek zamanı, kayıt başlangıcı girilmemişse None."""
    bas = inc.baslangic_ani(d)
    satirlar = []
    for i, t in enumerate(s["tespitler"], 1):
        kr = d["kararlar"].get(str(i)) or {}
        satirlar.append({"id": str(i), "bulan": "Program", "karar": kr.get("karar") or "bekleyen", "dayanak": t.get("dayanak"),
                         "arac_no": t.get("no"), "plaka": t.get("plaka"), "tur": t["tur"], "t": t["t"], **_gorevli(kr)})
    for e in d["eklenen"]:
        satirlar.append({"id": e["id"], "bulan": "Görevli", "karar": "eklenen", "dayanak": None, "arac_no": None, "plaka": None,
                         "tur": e["tur"], "t": e["t"], **_gorevli(e)})
    for x in satirlar:
        x["an"] = (bas + dt.timedelta(seconds=x["t"])).isoformat(timespec="milliseconds") if bas else None
    return satirlar


def _gorevli(k: dict) -> dict:
    return {"not": k.get("not") or "", "inceleyen": k.get("inceleyen") or "", "inceleme_zamani": k.get("zaman") or ""}


def suz(satirlar: list[dict], *, tur: str = "", karar: str = "", kamera: str = "", ilk: str = "", son: str = "",
        q: str = "") -> tuple[list[dict], int]:
    """Süzgece uyan olaylar (yeniden eskiye) ve tarih verildiği hâlde zamanı bilinmediği için listeye girmeyenlerin sayısı.
    ilk, son: gün ("2026-12-27"), ikisi de dahil."""
    q = _kucuk(q.strip())
    uyan = [x for x in satirlar if (not tur or x["tur"] == tur) and (not karar or x["karar"] == karar)
            and (not kamera or x["kamera_adi"] == kamera)
            and (not q or q in _kucuk(" ".join(str(x[k] or "") for k in ("video", "kamera_adi", "yer", "plaka", "not", "inceleyen"))))]
    tarihsiz = 0
    if ilk or son:
        tarihsiz = sum(x["an"] is None for x in uyan)
        uyan = [x for x in uyan if x["an"] and (not ilk or x["an"][:10] >= ilk) and (not son or x["an"][:10] <= son)]
    # Zamanı bilinenler önce; bilinmeyenler analiz sırasıyla (kimlik analiz zamanıyla başlar)
    return sorted(uyan, key=lambda x: (x["an"] is not None, x["an"] or x.get("is", ""), x["t"]), reverse=True), tarihsiz


def _kucuk(m: str) -> str:
    """Aramada büyük/küçük harf ve ı/i ayrımı yapılmaz (dosya adları çoğu zaman Türkçe harfsizdir)."""
    return m.replace("İ", "i").lower().replace("ı", "i")


def _hucre(v) -> str:
    """Dosya adı ya da not "=", "+", "-", "@" ile başlarsa Excel onu formül sayıp çalıştırmasın."""
    v = "" if v is None else str(v)
    return "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r") else v


def csv_yaz(f, satirlar: list[dict], *, kayitli: bool = False) -> None:
    """f: metin dosyası (utf-8-sig, newline=""). Türkçe Excel ayracı noktalı virgül. kayitli: kamera, yer, dosya sütunları."""
    w = csv.writer(f, delimiter=";")
    w.writerow([*(["Kamera", "Yer", "Dosya"] if kayitli else []), "No", "Tür", "Videodaki zaman (sn)", "Tarih ve saat", "Bulan",
                "Karar", "Dayanak", "Araç no", "Plaka", "Not", "İnceleyen", "İnceleme zamanı"])
    for i, x in enumerate(satirlar, 1):
        saat = f"{dt.datetime.fromisoformat(x['an']):%d.%m.%Y %H:%M:%S}" if x["an"] else ""
        w.writerow([_hucre(v) for v in (*((x["kamera_adi"], x["yer"], x["video"]) if kayitli else ()), i, uzun_ad(x["tur"]),
                                        f"{x['t']:.2f}".replace(".", ","), saat, x["bulan"], KARAR_ADLARI[x["karar"]], x["dayanak"],
                                        x["arac_no"], x["plaka"], x["not"], x["inceleyen"], x["inceleme_zamani"])])
