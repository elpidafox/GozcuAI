"""Görevlinin incelemesi: her olay için karar ve not, programın kaçırdığı olaylar, kamera ve kayıt bilgisi.

Analiz klasöründe inceleme.json olarak durur; programın kendi sonucu (sonuc.json) hiç değiştirilmez.
Olay numarası, sonuc.json'daki tespitin sırasıdır (1'den); görevlinin eklediği olaylar "e1", "e2" ... alır.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading

from .turler import TURLER

KARARLAR = {"dogru": "Doğru", "yanlis": "Yanlış", "emin_degil": "Emin değil"}
KAYIT_ALANLARI = {"kamera_adi": 120, "yer": 200, "baslangic": 19, "inceleyen": 120}
NOT_BOYU = 1000
_KILIT = threading.Lock()


class GecersizIslem(ValueError):
    """Arayüzden gelen istek geçersiz; metni kullanıcıya gösterilir."""


def json_yaz(yol: str, veri) -> None:
    """Yarıda kesilse de eski dosya bozulmasın: yanına yazılır, sonra yerine konur."""
    gecici = yol + ".tmp"
    with open(gecici, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=1)
    os.replace(gecici, yol)


def json_oku(yol: str):
    with open(yol, encoding="utf-8") as f:
        return json.load(f)


def oku(klasor: str) -> dict:
    try:
        d = json_oku(os.path.join(klasor, "inceleme.json"))
    except FileNotFoundError:
        d = {}
    return {"kayit": d.get("kayit", {}), "kararlar": d.get("kararlar", {}), "eklenen": d.get("eklenen", [])}


def baslangic_ani(inceleme: dict) -> dt.datetime | None:
    b = inceleme["kayit"].get("baslangic")
    return dt.datetime.fromisoformat(b) if b else None


def _metin(veri, alan: str, sinir: int) -> str:
    d = veri.get(alan) or ""
    if not isinstance(d, str):
        raise GecersizIslem(f"{alan} metin olmalı")
    d = "".join(c for c in d if c.isprintable() or c == "\n").strip()
    if len(d) > sinir:
        raise GecersizIslem(f"En çok {sinir} harf yazılabilir")
    return d


def _sonuc(klasor: str) -> dict:
    try:
        return json_oku(os.path.join(klasor, "sonuc.json"))
    except FileNotFoundError:
        raise GecersizIslem("Analiz henüz bitmedi") from None


def _karar(klasor, d, istek):
    no = str(istek.get("olay"))
    karar = istek.get("karar")
    if karar is not None and str(karar) not in KARARLAR:
        raise GecersizIslem("Bilinmeyen karar")
    if not (no.isascii() and no.isdigit() and 1 <= int(no) <= len(_sonuc(klasor)["tespitler"])):
        raise GecersizIslem("Olay bulunamadı")
    metin = _metin(istek, "not", NOT_BOYU)
    if karar is None and not metin:
        d["kararlar"].pop(no, None)
    else:
        d["kararlar"][no] = {"karar": karar, "not": metin, **_imza(d, istek)}


def _imza(d, istek) -> dict:
    """Kararı veren: tarayıcıda kayıtlı ad, yoksa kayıt bilgisindeki."""
    return {"inceleyen": _metin(istek, "inceleyen", KAYIT_ALANLARI["inceleyen"]) or d["kayit"].get("inceleyen", ""), "zaman": dt.datetime.now().isoformat(timespec="seconds")}


def _ekle(klasor, d, istek):
    if str(istek.get("tur")) not in TURLER:
        raise GecersizIslem("Olay türü seçilmedi")
    t = istek.get("t")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= _sonuc(klasor)["sure_s"] + 1:
        raise GecersizIslem("Zaman videonun dışında")
    if len(d["eklenen"]) >= 1000:
        raise GecersizIslem("Çok fazla olay eklendi")
    no = f"e{max((int(e['id'][1:]) for e in d['eklenen']), default=0) + 1}"
    resim = _kare_kaydet(klasor, no, float(t))
    d["eklenen"].append({"id": no, "tur": istek["tur"], "t": round(float(t), 2), "not": _metin(istek, "not", NOT_BOYU),
                         "resim": resim, **_imza(d, istek)})
    d["eklenen"].sort(key=lambda e: e["t"])


def _kare_kaydet(klasor: str, no: str, t: float) -> str | None:
    """Eklenen olayın kanıt karesi: yüklenen videodan, olmazsa temiz.mp4'ten."""
    import cv2

    from .goruntu import yaz
    from .kaynak import video_ac
    girdi = os.path.join(klasor, "girdi")
    adaylar = [os.path.join(girdi, f) for f in (os.listdir(girdi) if os.path.isdir(girdi) else [])]
    for yol in [*adaylar, os.path.join(klasor, "temiz.mp4")]:
        if not os.path.isfile(yol):
            continue
        cap = video_ac(yol, donanim=False)
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, kare = cap.read()
        finally:
            cap.release()
        if ok:
            os.makedirs(os.path.join(klasor, "kanit"), exist_ok=True)
            ad = f"kanit/eklenen_{no}.jpg"
            yaz(os.path.join(klasor, ad), kare)
            return ad
    return None


def _cikar(klasor, d, istek):
    e = next((e for e in d["eklenen"] if e["id"] == istek.get("olay")), None)
    if e is None:
        raise GecersizIslem("Olay bulunamadı")
    d["eklenen"].remove(e)
    if e["resim"]:
        try:
            os.remove(os.path.join(klasor, "kanit", f"eklenen_{e['id']}.jpg"))
        except OSError:
            pass


def _kayit(klasor, d, istek):
    k = {ad: _metin(istek, ad, sinir) for ad, sinir in KAYIT_ALANLARI.items()}
    if k["baslangic"]:
        try:
            b = dt.datetime.fromisoformat(k["baslangic"])
        except ValueError:
            raise GecersizIslem("Kayıt başlangıcı geçersiz") from None
        if b.tzinfo is not None:
            raise GecersizIslem("Kayıt başlangıcı geçersiz")
        k["baslangic"] = b.isoformat(timespec="seconds")
    d["kayit"] = k


_ISLEMLER = {"karar": _karar, "ekle": _ekle, "cikar": _cikar, "kayit": _kayit}


def uygula(klasor: str, istek) -> dict:
    """Arayüzün tek değişiklik isteği: {"islem": "karar" | "ekle" | "cikar" | "kayit", ...}. Yeni durumu döndürür."""
    if not isinstance(istek, dict) or str(istek.get("islem")) not in _ISLEMLER:
        raise GecersizIslem("Geçersiz istek")
    with _KILIT:
        d = oku(klasor)
        _ISLEMLER[istek["islem"]](klasor, d, istek)
        json_yaz(os.path.join(klasor, "inceleme.json"), d)
    return d


def _oran(pay: int, payda: int) -> float | None:
    return round(100 * pay / payda, 1) if payda else None


def istatistik(tespitler: list[dict], inceleme: dict) -> dict:
    """Türe göre ve toplam: doğru, yanlış, emin değil, incelenmeyen, kaçan; bunlardan iki oran.

    isabet: doğru / (doğru + yanlış), programın bulduklarının ne kadarı gerçek.
    bulma : doğru / (doğru + kaçan), gerçek olayların ne kadarı bulundu. "Emin değil" ve incelenmeyenler
    oranlara girmez. bulma, görevlinin kaydın tamamını izleyip kaçanları eklediğini varsayar."""
    bos = lambda: dict.fromkeys(("bulunan", "dogru", "yanlis", "emin_degil", "bekleyen", "kacan"), 0)   # noqa: E731
    turler: dict[str, dict] = {}
    toplam = bos()
    for i, t in enumerate(tespitler, 1):
        karar = (inceleme["kararlar"].get(str(i)) or {}).get("karar") or "bekleyen"
        for s in (toplam, turler.setdefault(t["tur"], bos())):
            s["bulunan"] += 1
            s[karar] += 1
    for e in inceleme["eklenen"]:
        for s in (toplam, turler.setdefault(e["tur"], bos())):
            s["kacan"] += 1
    for s in (toplam, *turler.values()):
        s["isabet"], s["bulma"] = _oran(s["dogru"], s["dogru"] + s["yanlis"]), _oran(s["dogru"], s["dogru"] + s["kacan"])
    return {"toplam": toplam, "turler": turler}
