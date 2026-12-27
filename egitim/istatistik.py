"""
Raporun istatistik testleri: Wilson %95 güven aralıkları ve eşleştirilmiş karşılaştırmalar için McNemar testi.

Tüm sayılar kayıt dosyalarından, sistemdeki karar kurallarıyla yeniden üretilir (yeni etiketleme yok).
McNemar: aynı videolarda iki sürümün yalnızca birinin bulduğu videolar (b, c) üzerinden kesin (binom) test, iki yönlü.

  python egitim/istatistik.py --cikti cikti/istatistik.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egitim.kaza_duran_olc import duran_olaylari, genis, sinif_olaylari  # noqa: E402
from egitim.kaza_kosul_tablo import bulundu_mu  # noqa: E402
from egitim.kaza_sinif_olc import BELIRSIZ, alarmlar, kesisir, tekillestir  # noqa: E402
from ihlal.kaza_duran import DuranAracAyarlari  # noqa: E402
from ihlal.kaza_siniflandirici import KazaSinifAyarlari, durus_dogrulandi  # noqa: E402

K = "egitim_kosulari"


def wilson(x: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = x / n
    m = 1 + z * z / n
    orta = (p + z * z / (2 * n)) / m
    yari = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / m
    return max(0.0, orta - yari), min(1.0, orta + yari)


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """a ve b aynı videolar için bulundu/bulunamadı. Kesin iki yönlü binom testi."""
    assert len(a) == len(b)
    yalniz_a = sum(x and not y for x, y in zip(a, b))
    yalniz_b = sum(y and not x for x, y in zip(a, b))
    n = yalniz_a + yalniz_b
    k = min(yalniz_a, yalniz_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"a": sum(a), "b": sum(b), "n": len(a), "yalniz_a": yalniz_a, "yalniz_b": yalniz_b, "p": p}


def poisson_araligi(x: int, z: float = 0.05) -> tuple[float, float]:
    """Olay sayısı x için kesin (Garwood) %95 güven aralığı, ikiye bölme ile."""
    def cdf(k, m):
        t = s = math.exp(-m)
        for i in range(1, k + 1):
            t *= m / i
            s += t
        return s if k >= 0 else 0.0

    def kok(f, a, b):
        for _ in range(200):
            c = (a + b) / 2
            a, b = (c, b) if f(c) > 0 else (a, c)
        return (a + b) / 2
    alt = 0.0 if x == 0 else kok(lambda m: cdf(x - 1, m) - (1 - z / 2), 0.0, 10.0 * x + 10)
    ust = kok(lambda m: cdf(x, m) - z / 2, 0.0, 10.0 * x + 10)
    return alt, ust


def kaza_raporlari(v, ay: KazaSinifAyarlari, da: DuranAracAyarlari) -> tuple[bool, bool, float | None]:
    """(sınıflandırıcı buldu, duran araç kuralı buldu, ilk doğru olayın raporlandığı an − kaza anı).
    Duruşla doğrulanan alarm, doğrulamanın tamamlandığı anda raporlanır; diğerleri olay anında."""
    import numpy as np
    kt = float(v["kaza_t"])
    G = [(r[0], np.array(r[2] if len(r) > 2 else [], float).reshape(-1, 4)) for r in v["kayit"]]
    al = []
    for t0, k in alarmlar(v, ay.esik, ay.pencere, ay.min_boy_orani, tekrar=0.0):
        for i, (t, _) in enumerate(G):
            if t <= t0 or t - t0 > ay.dogrulama_s:
                continue
            if durus_dogrulandi([g for g in G[:i + 1] if t - g[0] <= ay.dogrulama_s + 3.0], t0, k, t, ay):
                al.append((t0, k, t))
                break
    al += [(t, k, t) for t, k in alarmlar(v, ay.dogrulamasiz_esik, ay.dogrulamasiz_pencere, ay.min_boy_orani, tekrar=0.0)]
    al.sort(key=lambda x: x[0])
    rapor = {id(k): r for _, k, r in al}
    al = [(t, k, rapor[id(k)]) for t, k in tekillestir([(t, k) for t, k, _ in al])]   # sistemdeki tekilleştirme
    s = [r for t, k, r in al if kt - 0.5 <= t <= kt + 4 and kesisir(k, v["kaza_kutu"])]
    d = [t for t, k in duran_olaylari(v, da) if kt - 1 <= t <= kt + 6 and kesisir(k, genis(v["kaza_kutu"]))]
    return bool(s), bool(d), (min(s + d) - kt) if (s or d) else None


def kavga_var(v, suzgec: bool, esik: float = 0.6, pencere: int = 4) -> bool:
    """Sistemdeki karar (ihlal/kavga.py): olasılık = min(hareket, görünüm), son 4 ölçüm ortalaması >= 0,6."""
    son: dict[int, list] = {}
    for _t, b, ph, pg, s in v["kayit"]:
        p = 0.0 if (s and suzgec) else min(ph, pg)
        son.setdefault(b, []).append(p)
        x = son[b][-pencere:]
        if len(x) == pencere and sum(x) / pencere >= esik:
            return True
    return False


def yukle(ad):
    return json.load(open(os.path.join(K, ad + ".json")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cikti", default="cikti/istatistik.json")
    a = p.parse_args()
    ay = KazaSinifAyarlari()
    S: dict = {"wilson": {}, "mcnemar": {}}

    # Kaza: güncel model (cls3) ve denenen cls7 / beş model ortalaması, ACCIDENT test (201 video)
    kaza = {ad: [bulundu_mu(v, ay) for v in yukle(f)] for ad, f in
            (("cls3", "kaza_1280_test"), ("cls7", "kaza7_test"), ("ort", "ens7_ort_test"))}
    S["mcnemar"]["kaza_cls3_cls7"] = mcnemar(kaza["cls3"], kaza["cls7"])
    S["mcnemar"]["kaza_cls3_ort"] = mcnemar(kaza["cls3"], kaza["ort"])

    # Duran araç kuralının katkısı ve raporlama gecikmesi (aynı 201 test videosu)
    da = DuranAracAyarlari()
    R = [kaza_raporlari(v, ay, da) for v in yukle("kaza_1280_test")]
    assert sum(a or b for a, b, _ in R) == sum(kaza["cls3"])
    S["mcnemar"]["kaza_duran_katki"] = mcnemar([a or b for a, b, _ in R], [a for a, _, _ in R])
    g = sorted(x for _, _, x in R if x is not None)
    S["gecikme"] = {"n": len(g), "medyan": statistics.median(g), "c25": statistics.quantiles(g, n=4)[0],
                    "c75": statistics.quantiles(g, n=4)[2], "en_az": g[0], "en_cok": g[-1],
                    "iki_sn": sum(x <= 2 for x in g), "dort_sn": sum(x <= 4 for x in g)}
    # Kazasız trafikte yanlış alarm hızı (Poisson %95), belirsiz video hariç
    T = [v for v in yukle("kaza_1280_trafik") if v["video"] not in BELIRSIZ]
    fs = sum(len(sinif_olaylari(v, ay)) for v in T)
    fd = sum(len(duran_olaylari(v, da)) for v in T)
    dk = sum(v["kayit"][-1][0] for v in T) / 60
    pa = poisson_araligi(fs + fd)
    S["yanlis_alarm"] = {"video": len(T), "dakika": dk, "sinif": fs, "duran": fd, "toplam": fs + fd,
                         "hiz": (fs + fd) / dk, "alt": pa[0] / dk, "ust": pa[1] / dk}

    # Ekran kartı / işlemci: aynı 150 ACCIDENT doğrulama videosu, sınıflandırıcı (sistem ayarı)
    def sinif_buldu(v):
        return any(v["kaza_t"] - 0.5 <= t <= v["kaza_t"] + 4 and kesisir(k, v["kaza_kutu"]) for t, k in sinif_olaylari(v, ay))
    e = os.path.join(K, "esdegerlik")
    val = {v["video"] for v in yukle("kaza_1280_val")}          # ACCIDENT doğrulama bölümü (150 video)
    gpu = [v for v in json.load(open(os.path.join(e, "dml_val.json"))) if v["video"] in val]
    cpu = [v for v in json.load(open(os.path.join(e, "islemci_val.json"))) if v["video"] in val]
    assert [v["video"] for v in gpu] == [v["video"] for v in cpu]
    S["mcnemar"]["dml_islemci"] = mcnemar([sinif_buldu(v) for v in gpu], [sinif_buldu(v) for v in cpu])

    # Kavga: süzgeçler açık / kapalı (aynı kayıtlar)
    for ad, f in (("gozetim", "kavga5_test"), ("rwf", "kavga5_rwftum")):
        V = [v for v in yukle(f) if v["kavga"]]
        S["mcnemar"][f"kavga_{ad}_suzgec"] = mcnemar([kavga_var(v, False) for v in V], [kavga_var(v, True) for v in V])
        N = [v for v in yukle(f) if not v["kavga"]]
        S["mcnemar"][f"kavga_{ad}_suzgec_yanlis"] = mcnemar([kavga_var(v, False) for v in N], [kavga_var(v, True) for v in N])

    # Wilson aralıkları
    for ad, (x, n) in {
        "kaza_test_guncel": (sum(kaza["cls3"]), 201), "kaza_test_vize": (52, 201),
        "kaza_kosul_tum": (149, 351),
        "kavga_gozetim_bulunan": (37, 42), "kavga_gozetim_yanlis": (9, 38),
        "kavga_rwf_bulunan": (166, 200), "kavga_rwf_yanlis": (16, 200), "kavga_rwf_dogruluk": (350, 400),
        "kavga_trafik_yanlis": (0, 19), "tr_plaka": (14, 14),
        "plaka_tek_kare": (16, 26), "plaka_oylama": (44, 54),     # 72 izin plaka görüntüsüyle karşılaştırılması (rapor, Bölüm 2.4)
        "dml_bulunan": (S["mcnemar"]["dml_islemci"]["a"], 150), "islemci_bulunan": (S["mcnemar"]["dml_islemci"]["b"], 150),
    }.items():
        S["wilson"][ad] = {"x": x, "n": n, "alt": wilson(x, n)[0], "ust": wilson(x, n)[1]}

    for ad, m in S["mcnemar"].items():
        print(f"McNemar {ad:28s} {m['a']:3d} / {m['b']:3d} (n={m['n']})  yalnız birinci {m['yalniz_a']}, yalnız ikinci {m['yalniz_b']}  p={m['p']:.4f}")
    for ad, w in S["wilson"].items():
        print(f"Wilson  {ad:28s} {w['x']}/{w['n']} = %{100 * w['x'] / w['n']:.1f}  [%{100 * w['alt']:.1f}, %{100 * w['ust']:.1f}]")
    print("Gecikme", {k: round(x, 2) for k, x in S["gecikme"].items()})
    print("Yanlış alarm", {k: round(x, 2) for k, x in S["yanlis_alarm"].items()})
    json.dump(S, open(a.cikti, "w"), indent=1)


if __name__ == "__main__":
    main()
