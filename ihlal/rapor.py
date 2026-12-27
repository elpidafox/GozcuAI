"""
Analizin sonuç dosyaları: sonuc.json (arayüz ve rapor okur), rapor.html ve olaylar.csv.

sonuc_json_yaz analizin sonunda bir kez çalışır (ihlaller.csv, plakalar.csv, kanit/, klip/). rapor_yaz yalnızca
sonuc.json ile görevlinin incelemesini (inceleme.json) okur; inceleme değiştikçe yeniden çağrılır. Rapor internet
gerektirmez, çıktı klasörüyle birlikte taşınabilir.
"""

from __future__ import annotations

import csv
import datetime as dt
import html
import os

from . import inceleme as inc
from .goruntu import genisletilmis_kesit, oku, yaz
from .olaylar import csv_yaz, olay_satirlari
from .turler import OLAY_TURLERI, TURLER, uzun_ad

# Tespitin dayanağı (ihlaller.csv "kaynak" sütunu) -> arayüzde ve raporda gösterilen açıklama
DAYANAKLAR = {
    "isik": "Kırmızıda durma çizgisini geçti", "isik-kalkis": "Kırmızıda kalkış",
    "isik-benzetim": "Benzetim (gerçek ihlal değil)", "carpisma": "Çarpışma (temas + duruş)",
    "siniflandirici": "Kaza/kavga modeli", "duran_arac": "Akan trafikte aniden duran araç",
    "serit": "Sürekli çizgiyi geçti", "yol": "Yolda, geçit dışında", "akis": "Trafiğe ters yönde",
}


def _csv_oku(klasor: str, ad: str) -> list[dict]:
    try:
        with open(os.path.join(klasor, ad), encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def _varsa(klasor: str, goreli: str) -> str | None:
    return goreli if os.path.exists(os.path.join(klasor, goreli)) else None


def _yakin_goruntu(klasor: str, kanit: str, kutu) -> str | None:
    """Kanıt karesinden aracın çevresini keser (kanit/yakin_*.jpg); klasöre göre yolunu döndürür."""
    kare = oku(os.path.join(klasor, "kanit", kanit))
    kesit = genisletilmis_kesit(kare, kutu, 0.6) if kare is not None else None
    if kesit is None or not kesit.size:
        return None
    ad = "kanit/yakin_" + kanit
    yaz(os.path.join(klasor, ad), kesit)
    return ad


def sonuc_json_yaz(klasor: str, *, video: str, sure_s: float, kamera: str, islem_s: float, turler: list[str],
                   bilgiler: list[tuple[str, str]] = (), notlar: list[str] = (), plaka_denendi: bool = True,
                   delil: dict | None = None) -> str:
    """turler: denetlenen bütün kurallar (hiç bulunmayanlar da raporda 0 ile görünür).
    bilgiler: rapora yazılacak (ad, değer); notlar: uyarı satırları (ör. benzetim); delil: ihlal/delil.py."""
    tespitler = []
    for s in _csv_oku(klasor, "ihlaller.csv"):
        kanit = s["kanit_goruntusu"]
        tespitler.append({
            "tur": s["ihlal"], "t": round(float(s["zaman_s"]), 2), "no": int(s["arac_id"]) or None,
            "sinif": s["arac_sinifi"], "dayanak": DAYANAKLAR.get(s["kaynak"].split(":")[0], s["kaynak"]),
            "benzetim": "benzetim" in s["kaynak"], "kare": s["kare"], "resim": "kanit/" + kanit,
            "yakin": _yakin_goruntu(klasor, kanit, tuple(int(s[a]) for a in ("x1", "y1", "x2", "y2"))),
            "klip": _varsa(klasor, "klip/" + os.path.splitext(kanit)[0] + ".mp4"), "plaka": s.get("plaka") or None})
    # Zaman sırası: ihlaller.csv'de plakası oylanan araçlar sonradan yazılır
    tespitler.sort(key=lambda t: t["t"])
    plakalar = [{"tur": k["tur"], "t": float(k["olay_zamani_s"]), "no": int(k["arac_id"]), "arac": k["arac_goruntusu"],
                 "plaka_resim": k["plaka_goruntusu"] or None, "plaka": k["plaka_metni"] or None, "olay": k["olay"],
                 "plaka_disi": k.get("bicim_disi_metin") or None} for k in _csv_oku(klasor, "plakalar.csv")]
    yol = os.path.join(klasor, "sonuc.json")
    inc.json_yaz(yol, {
        "video": video, "sure_s": round(sure_s, 1), "kamera": kamera, "islem_s": round(islem_s), "turler": turler,
        "tespitler": tespitler, "plakalar": plakalar, "bilgiler": [list(b) for b in bilgiler], "notlar": list(notlar),
        "plaka_denendi": plaka_denendi, "delil": delil, "video_url": _varsa(klasor, "sonuc.mp4"),
        "temiz_url": _varsa(klasor, "temiz.mp4"), "araclar_url": _varsa(klasor, "araclar.json"), "rapor": "rapor.html"})
    return yol


# ---------------------------------------------------------------- rapor

# Arayüzle (arayuz/static/index.html) aynı renkler; yazdırınca her zaman açık tema
_STIL = """
:root{color-scheme:light;--zemin:#f2f3f3;--yuzey:#fff;--kenar:#d3d7d9;--yazi:#1b1e20;--soluk:#596066;--vurgu:#1d5c94;--hata:#b3261e}
@media screen and (prefers-color-scheme:dark){:root{color-scheme:dark;--zemin:#151719;--yuzey:#1c1f21;--kenar:#33383c;--yazi:#dde1e3;--soluk:#98a0a6;--vurgu:#7fb4e2;--hata:#f2877f}}
*{box-sizing:border-box}body{margin:0;background:var(--zemin);color:var(--yazi);font:13.5px/1.5 "Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p,dl,dd{margin:0}
main{max-width:980px;margin:0 auto;padding:26px 24px 40px}
.ust{display:flex;align-items:baseline;gap:14px;border-bottom:2px solid var(--yazi);padding-bottom:8px;margin-bottom:18px}
.ust h1{font-size:19px}.ust span{color:var(--soluk);margin-left:auto}
.ust button{font:inherit;color:inherit;cursor:pointer;border:1px solid var(--kenar);background:var(--yuzey);border-radius:4px;padding:4px 12px}
.sonuc{font-size:16px;font-weight:600;margin-bottom:14px}
h2{font-size:14.5px;margin:26px 0 8px}
dl{display:grid;grid-template-columns:160px minmax(0,1fr);gap:4px 14px}dt{color:var(--soluk)}dd{overflow-wrap:anywhere}
table{border-collapse:collapse;width:100%;background:var(--yuzey);border:1px solid var(--kenar)}
th,td{padding:6px 10px;border-top:1px solid var(--kenar);text-align:right}th{color:var(--soluk);font-weight:600;font-size:12.5px}
th:first-child,td:first-child{text-align:left}tr.toplam td{font-weight:600}
.not{color:var(--soluk);margin-top:8px}
.olay{background:var(--yuzey);border:1px solid var(--kenar);margin-bottom:12px;display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);break-inside:avoid}
.olay img{display:block;width:100%;height:auto;max-height:420px;object-fit:contain;background:#0d0e0f}.olay .yakin{max-height:170px}
.olay .metin{padding:10px 12px}.olay h3{font-size:14px;margin-bottom:6px;display:flex;gap:8px;align-items:baseline}
.olay dl{grid-template-columns:78px minmax(0,1fr);gap:2px 10px}.renk{width:9px;height:9px;border-radius:2px;flex:none}
.karar{margin-left:auto;font-size:12.5px;font-weight:600;border:1px solid currentColor;border-radius:3px;padding:0 7px;white-space:nowrap}
.karar.yanlis{color:var(--hata)}.karar.bekleyen,.karar.emin_degil{color:var(--soluk)}
.gorevli{margin-top:8px;padding-top:8px;border-top:1px solid var(--kenar);white-space:pre-wrap;overflow-wrap:anywhere}
.plaka{font:600 14px Consolas,ui-monospace,monospace;letter-spacing:.03em}
.plakalar{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
.pk{background:var(--yuzey);border:1px solid var(--kenar);break-inside:avoid}.pk .foto{display:grid;grid-template-columns:1fr 1fr;background:#0d0e0f}
.pk img{display:block;width:100%;height:100px;object-fit:contain}.pk .yok{display:grid;place-items:center;color:#98a0a6;font-size:12.5px}.pk p{padding:7px 10px}
.ozet-deger{font:12.5px Consolas,ui-monospace,monospace}
footer{color:var(--soluk);margin-top:28px;border-top:1px solid var(--kenar);padding-top:10px}
@media (max-width:700px){.olay{grid-template-columns:1fr}main{padding:16px 12px}dl{grid-template-columns:110px minmax(0,1fr)}}
@media print{body{background:#fff;font-size:11px}main{max-width:none;padding:0}.ust button{display:none}.olay img{max-height:270px}@page{size:A4;margin:14mm}}
"""
BETIK = "document.getElementById('yazdir').onclick=()=>print()"      # sunucu yalnızca bu betiğe izin verir


def _sure(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def zaman_yazisi(t: float, baslangic: dt.datetime | None) -> str:
    """Videodaki zaman (arayüzdeki gibi 0:11,6); kaydın başlangıcı biliniyorsa gerçek saatle birlikte."""
    o = int(t * 10 + 0.001)
    an = f"{o // 600}:{o // 10 % 60:02d},{o % 10}"
    return an if baslangic is None else f"{baslangic + dt.timedelta(seconds=t):%H:%M:%S} (videoda {an})"


def _dl(satirlar) -> str:
    """Değeri boş olmayan (ad, html değer) satırları."""
    return "<dl>" + "".join(f"<dt>{html.escape(a)}</dt><dd>{d}</dd>" for a, d in satirlar if d) + "</dl>"


def _resim(yol: str | None, ad: str, sinif: str = "") -> str:
    if not yol:
        return ""
    y = html.escape(yol)
    return f"<a href='{y}'><img class='{sinif}' src='{y}' alt='{ad}'></a>"


def _yuzde(v: float | None) -> str:
    return "" if v is None else f"%{v:.1f}".replace(".", ",").removesuffix(",0")


def _olay_karti(no: str, tur: str, durum: str, durum_adi: str, resimler: str, satirlar, gorevli: str) -> str:
    renk = TURLER[tur].renk if tur in TURLER else "#7d8790"
    return (f"<article class='olay'><div>{resimler}</div><div class='metin'><h3><i class='renk' style='background:{renk}'></i>"
            f"{no}. {html.escape(uzun_ad(tur))}<span class='karar {durum}'>{durum_adi}</span></h3>{_dl(satirlar)}"
            + (f"<p class='gorevli'>{html.escape(gorevli)}</p>" if gorevli else "") + "</div></article>")


def _ozet_cumlesi(sayac: dict[str, int]) -> str:
    ihlal = sum(n for t, n in sayac.items() if t not in OLAY_TURLERI)
    olaylar = [f"{n} {TURLER[t].kisa.lower()}" for t, n in sayac.items() if t in OLAY_TURLERI and n]
    if not ihlal and not olaylar:
        return "Bu kayıtta ihlal bulunmadı."
    return ", ".join(([f"{ihlal} ihlal"] if ihlal else []) + olaylar) + " bulundu" + (
        "" if ihlal else "; trafik ihlali yok") + "."


def _inceleme_cumlesi(t: dict) -> str:
    """Görevlinin kararlarının özeti; hiç inceleme yoksa boş."""
    p = [f"{t[a]} olay {ad}" for a, ad in (("dogru", "doğru"), ("yanlis", "yanlış"), ("emin_degil", "belirsiz"),
                                           ("bekleyen", "incelenmedi"), ("kacan", "sonradan eklendi")) if t[a]]
    return "Görevli incelemesi: " + ", ".join(p) + "."


def _sayi_tablosu(turler: list[str], st: dict, incelendi: bool) -> str:
    alanlar = [("bulunan", "Bulunan")]
    if incelendi:
        alanlar += [("dogru", "Doğru"), ("yanlis", "Yanlış"), ("emin_degil", "Emin değil"), ("bekleyen", "İncelenmedi"),
                    ("kacan", "Kaçan")]
    satir = lambda ad, s, sinif="": (f"<tr class='{sinif}'><td>{html.escape(ad)}</td>"   # noqa: E731
                                     + "".join(f"<td>{s.get(a, 0)}</td>" for a, _ in alanlar)
                                     + (f"<td>{_yuzde(s.get('isabet'))}</td><td>{_yuzde(s.get('bulma'))}</td>" if incelendi else "")
                                     + "</tr>")
    bas = "<tr><th>Tür</th>" + "".join(f"<th>{ad}</th>" for _, ad in alanlar) + (
        "<th>İsabet</th><th>Bulma</th>" if incelendi else "") + "</tr>"
    govde = "".join(satir(uzun_ad(t), st["turler"].get(t, {})) for t in dict.fromkeys([*turler, *st["turler"]]))
    return f"<table>{bas}{govde}{satir('Toplam', st['toplam'], 'toplam')}</table>"


def _plaka_bolumu(plakalar: list[dict], bas) -> str:
    """Kaza ve kırmızı ışıktaki araçların fotoğrafları ve plaka görüntüleri."""
    if not plakalar:
        return ""
    e = html.escape
    p = [f"<h2>Plaka görüntüleri ({len(plakalar)} araç)</h2><div class='plakalar'>"]
    for k in plakalar:
        metin = (f"<span class='plaka'>{e(k['plaka'])}</span>" if k["plaka"] else
                 f"<span class='plaka'>{e(k['plaka_disi'])}</span> (Türkiye biçiminde değil)" if k.get("plaka_disi")
                 else "Metin okunamadı")
        p.append(f"<div class='pk'><div class='foto'>{_resim(k['arac'], 'Araç')}"
                 f"{_resim(k['plaka_resim'], 'Plaka') or '<div class=yok>Plaka görünmüyor</div>'}</div>"
                 f"<p>{e(uzun_ad(k['tur']))}, {zaman_yazisi(k['t'], bas)}, araç #{k['no']}<br>{metin}</p></div>")
    return "".join(p) + "</div>"


def _delil_bolumu(d: dict | None) -> str:
    if not d:
        return ""
    e = html.escape
    ozet = lambda x: f"<span class='ozet-deger'>{e(x)}</span>" if x else ""   # noqa: E731
    boyut = f"{d['boyut']:,} bayt".replace(",", ".") if d.get("boyut") else ""
    return "<h2>Delil bilgisi</h2>" + _dl([
        ("İncelenen dosya", e(d["dosya"])), ("Boyut", boyut), ("SHA-256", ozet(d.get("sha256"))),
        ("Analiz tarihi", f"{dt.datetime.fromisoformat(d['tarih']):%d.%m.%Y %H:%M:%S}"),
        ("Program sürümü", "GözcüAI " + e(d["surum"])),
        ("Ayarlar", "<br>".join(f"{e(a)}: {e(v)}" for a, v in d["ayarlar"])),
        ("Modeller", "<br>".join(f"{e(m['ad'])} {ozet(m['sha256'][:16])}" for m in d["modeller"]))])


def rapor_yaz(klasor: str) -> str:
    """sonuc.json ve inceleme.json'dan rapor.html ile olaylar.csv'yi yazar; raporun yolunu döndürür."""
    s = inc.json_oku(os.path.join(klasor, "sonuc.json"))
    d = inc.oku(klasor)
    st = inc.istatistik(s["tespitler"], d)
    incelendi = bool(d["kararlar"] or d["eklenen"])
    k, bas, e = d["kayit"], inc.baslangic_ani(d), html.escape
    sayac = {t: st["turler"].get(t, {}).get("bulunan", 0) for t in dict.fromkeys([*s["turler"], *st["turler"]])}
    p = ["<!doctype html><html lang='tr'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Rapor: {e(s['video'])}</title><style>{_STIL}</style></head><body><main>",
         f"<div class='ust'><h1>GözcüAI inceleme raporu</h1><span>{dt.datetime.now():%d.%m.%Y %H:%M}</span>"
         "<button id='yazdir' type='button'>Yazdır</button></div>",
         f"<p class='sonuc'>{e(_ozet_cumlesi(sayac))}"
         + (f"<br>{_inceleme_cumlesi(st['toplam'])}" if incelendi else "") + "</p>"]
    bitis = bas + dt.timedelta(seconds=s["sure_s"]) if bas else None
    p.append(_dl([("Video", e(s["video"])), ("Kamera", e(k.get("kamera_adi") or "")), ("Yer", e(k.get("yer") or "")),
                  ("Kayıt zamanı", f"{bas:%d.%m.%Y %H:%M:%S} - {bitis:%H:%M:%S}" if bas else ""),
                  ("Kamera türü", "Drone" if s["kamera"] == "drone" else "Sabit kamera"), ("Süre", _sure(s["sure_s"])),
                  *((a, e(v)) for a, v in s.get("bilgiler", [])), ("İnceleyen", e(k.get("inceleyen") or ""))]))
    p.append("<h2>Kontrol edilenler</h2>" + _sayi_tablosu(s["turler"], st, incelendi))
    if incelendi:
        p.append("<p class='not'>İsabet: doğru / (doğru + yanlış). Bulma: doğru / (doğru + kaçan); görevlinin kaydın tamamını "
                 "izleyip kaçan olayları eklediği varsayılır. Emin olunmayan ve incelenmeyen olaylar oranlara girmez.</p>")
    p += [f"<p class='not'>Not: {e(n)}</p>" for n in s.get("notlar", [])]

    if s["tespitler"]:
        p.append(f"<h2>Programın bulduğu olaylar ({len(s['tespitler'])})</h2>")
    for i, t in enumerate(s["tespitler"], 1):
        kr = d["kararlar"].get(str(i)) or {}
        durum = kr.get("karar") or "bekleyen"
        insan = t["sinif"] == "insan"
        plaka = (f"<span class='plaka'>{e(t['plaka'])}</span>" if t["plaka"] else
                 "okunamadı" if t["no"] and not insan and s.get("plaka_denendi", s["kamera"] == "sabit") else "")
        p.append(_olay_karti(str(i), t["tur"], durum, inc.KARARLAR.get(durum, "İncelenmedi"),
                             _resim(t["resim"], "Kanıt karesi") + _resim(t["yakin"], "Yakın görüntü", "yakin"),
                             [("Zaman", zaman_yazisi(t["t"], bas)), ("Kare", e(t.get("kare") or "")),
                              ("Dayanak", e(t["dayanak"])),
                              ("Yaya no" if insan else "Araç no", f"#{t['no']}" if t["no"] else ""), ("Plaka", plaka),
                              ("İnceleyen", e(kr.get("inceleyen") or ""))], kr.get("not") or ""))
    if d["eklenen"]:
        p.append(f"<h2>Görevlinin eklediği, programın kaçırdığı olaylar ({len(d['eklenen'])})</h2>")
    for i, t in enumerate(d["eklenen"], len(s["tespitler"]) + 1):
        p.append(_olay_karti(str(i), t["tur"], "eklenen", "Görevli ekledi", _resim(t["resim"], "Kanıt karesi"),
                             [("Zaman", zaman_yazisi(t["t"], bas)), ("Ekleyen", e(t.get("inceleyen") or ""))], t["not"]))
    p.append(_plaka_bolumu(s["plakalar"], bas))
    p.append(_delil_bolumu(s.get("delil")))
    p.append("<footer>Programın bulduğu olaylar otomatik tespittir. Kesin karar, kanıt görüntülerini inceleyen görevlinindir."
             f"</footer></main><script>{BETIK}</script></body></html>")
    yol = os.path.join(klasor, "rapor.html")
    with open(yol, "w", encoding="utf-8") as f:
        f.write("".join(p))
    with open(os.path.join(klasor, "olaylar.csv"), "w", encoding="utf-8-sig", newline="") as f:
        csv_yaz(f, olay_satirlari(s, d))
    return yol
