"""
"Akan trafikte duran araç" kuralını (ihlal/kaza_duran.py) kaza_sinif_olc.py kayıtlarından ölçer;
sınıflandırıcıyla (varsayılan ayarlar, duruş doğrulamalı) birlikte toplam sonucu da yazar.

  python egitim/kaza_duran_olc.py --kayit egitim_kosulari/kaza_dusuk_val.json egitim_kosulari/kaza_dusuk_trafik.json
         [--ayar durma_s=6 akis=3]
Kaza sayılır: olay kaza anından 1 sn önce ile 6 sn sonrası arasında ve kutusu kaza kutusunun
(her yönde kendi boyu kadar genişletilmiş) içine değiyor.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egitim.kaza_sinif_olc import BELIRSIZ, alarmlar, dogrula, kesisir, tekillestir  # noqa: E402
from ihlal.kaza_duran import DuranArac, DuranAracAyarlari  # noqa: E402
from ihlal.kaza_siniflandirici import KazaSinifAyarlari  # noqa: E402


def genis(k):
    w, h = k[2] - k[0], k[3] - k[1]
    return [k[0] - w, k[1] - h, k[2] + w, k[3] + h]


def duran_olaylari(v, ay: DuranAracAyarlari):
    d = DuranArac(ay)
    kisa = min(v["hw"])
    sonuc = []
    for r in v["kayit"]:
        sonuc += [(o.t, o.kutu) for o in d.guncelle(r[0], r[2] if len(r) > 2 else [], kisa)]
    return sonuc


def sinif_olaylari(v, sa: KazaSinifAyarlari):
    """Sistemdeki gibi: duruşla doğrulanan alarmlar + çok emin (doğrulamasız) alarmlar."""
    al = dogrula(v, alarmlar(v, sa.esik, sa.pencere, sa.min_boy_orani, tekrar=0.0), sa)
    if sa.dogrulamasiz_pencere:
        al += alarmlar(v, sa.dogrulamasiz_esik, sa.dogrulamasiz_pencere, sa.min_boy_orani, tekrar=0.0)
    return tekillestir(sorted(al, key=lambda x: x[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kayit", nargs="+", required=True)
    p.add_argument("--ayar", nargs="*", default=[], help="DuranAracAyarlari alanları, ör. durma_s=6 akis=3")
    a = p.parse_args()
    ay = DuranAracAyarlari()
    for s in a.ayar:
        k, v = s.split("=")
        setattr(ay, k, type(getattr(ay, k))(v))
    sa = KazaSinifAyarlari()
    V = [v for f in a.kayit for v in json.load(open(f))]
    acc = [v for v in V if v["kaza_kutu"]]
    tr = [v for v in V if not v["kaza_kutu"] and v["video"] not in BELIRSIZ]
    sinif_b = duran_b = birlikte = 0
    for v in acc:
        s = any(v["kaza_t"] - 0.5 <= t <= v["kaza_t"] + 4 and kesisir(k, v["kaza_kutu"])
                for t, k in sinif_olaylari(v, sa))
        d = any(v["kaza_t"] - 1 <= t <= v["kaza_t"] + 6 and kesisir(k, genis(v["kaza_kutu"]))
                for t, k in duran_olaylari(v, ay))
        sinif_b += s
        duran_b += d
        birlikte += s or d
    sinif_y = duran_y = 0
    for v in tr:
        sinif_y += len(sinif_olaylari(v, sa))
        ol = duran_olaylari(v, ay)
        duran_y += len(ol)
        for t, k in ol:
            print("  trafik:", v["video"], round(t, 1), k)
    n = len(acc)
    print(f"kaza videosu {n}: sınıflandırıcı {sinif_b}, duran araç {duran_b}, birlikte {birlikte} (%{100 * birlikte / max(n, 1):.1f})")
    print(f"trafik ({len(tr)} video) yanlış alarm: sınıflandırıcı {sinif_y}, duran araç {duran_y}")


if __name__ == "__main__":
    main()
