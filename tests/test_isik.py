"""Kırmızı ışık: lamba rengi ve trafikten öğrenilen durma çizgisi."""

import cv2
import numpy as np

from ihlal import Iz
from ihlal.isik import IsikAyarlari, KirmiziIsikDenetimi, lamba_rengi

FPS = 10.0
BOY = 60.0


def lamba(renk_bgr, y=30):
    img = np.full((60, 24, 3), 25, np.uint8)
    cv2.circle(img, (12, y), 8, renk_bgr, -1)
    return img


def test_lamba_renkleri():
    assert lamba_rengi(lamba((40, 40, 255))) == "kirmizi"
    assert lamba_rengi(lamba((60, 230, 40))) == "yesil"
    assert lamba_rengi(lamba((30, 200, 250))) == "sari"
    assert lamba_rengi(lamba((25, 25, 25))) is None


def test_parlak_kirmizi_lamba_ustte_sari_gorunse_de_kirmizi():
    assert lamba_rengi(lamba((30, 200, 250), y=10)) == "kirmizi"


class SahteIsik:
    """Zaman çizelgesi: t < kirmizi_bas yeşil, kirmizi_bas <= t < yesil_bas kırmızı."""

    def __init__(self, kirmizi_bas, yesil_bas):
        self.kb, self.yb = kirmizi_bas, yesil_bas
        self.ayarlar = IsikAyarlari()
        self.durum = None

    def ayarla(self, t):
        self.durum = "kirmizi" if self.kb <= t < self.yb else "yesil"

    def kirmizi_suresi(self, t):
        return t - self.kb if self.durum == "kirmizi" else 0.0


def arac(iz_id, s, d):
    """s: akış yönünde ilerleme (görüntüde yukarı, y = 2000 - s), d: yana konum (x)."""
    x, y = d, 2000 - s
    return Iz(iz_id, (x - 15, y - 30, x + 15, y + 30), (x, y), BOY)


def oynat(senaryo, n_kare, isik):
    """senaryo(k) -> [(iz_id, x, y)]"""
    d = KirmiziIsikDenetimi(isik)
    ihl = []
    for k in range(n_kare):
        t = k / FPS
        isik.ayarla(t)
        ihl += d.guncelle(t, f"{k}.jpg", [arac(*a) for a in senaryo(k)])
    return d, ihl


def kuyruk(k, x_dur, hiz_px=12.0, giris=(0, 20)):
    """Sağa giden iki araç, kırmızıda x_dur ve x_dur-80'de durur."""
    out = []
    for i, (k0, hedef) in enumerate(zip(giris, (x_dur, x_dur - 80))):
        if k >= k0:
            out.append((i, min(100 + (k - k0) * hiz_px, hedef), 500))
    return out


def test_yandan_gecen_trafik_cizgi_ogretmez():
    # Yandan geçen trafik (görüntüde yatay) kırmızıda kuyrukta dursa da çizgi öğrenilmez
    isik = SahteIsik(kirmizi_bas=2.0, yesil_bas=30.0)
    d = KirmiziIsikDenetimi(isik)
    for k in range(200):
        t = k / FPS
        isik.ayarla(t)
        x = min(100 + k * 12.0, 800)
        d.guncelle(t, f"{k}.jpg", [Iz(1, (x - 30, 485, x + 30, 515), (x, 500), BOY)])
    assert d.cizgiler == []


def test_durma_cizgisi_ogrenilir_ve_kirmizida_gecen_yakalanir():
    isik = SahteIsik(kirmizi_bas=2.0, yesil_bas=30.0)

    def senaryo(k):
        out = kuyruk(k, 800)
        if k >= 120:   # kırmızı sürerken yan şeritten gelip çizgiyi geçen araç
            out.append((9, 100 + (k - 120) * 15.0, 540))
        return out

    d, ihl = oynat(senaryo, 260, isik)
    assert len(d.cizgiler) == 1 and abs(d.cizgiler[0].konum - (830 - 2000)) < 1
    assert [(i.iz_id, i.tur) for i in ihl] == [(9, "kirmizi_isik")]


def test_yesilde_gecen_ihlal_degil():
    isik = SahteIsik(kirmizi_bas=2.0, yesil_bas=11.0)

    def senaryo(k):
        out = kuyruk(k, 800)
        if k >= 120:   # yeşil yandıktan sonra geçer
            out.append((9, 100 + (k - 120) * 15.0, 540))
        return out

    assert oynat(senaryo, 260, isik)[1] == []


def test_karsi_yondeki_arac_cizgiye_takilmaz():
    isik = SahteIsik(kirmizi_bas=2.0, yesil_bas=30.0)

    def senaryo(k):
        out = kuyruk(k, 800)
        if k >= 120:   # sola giden araç (karşı yön): bu çizgi onu yönetmez
            out.append((9, 1500 - (k - 120) * 15.0, 520))
        return out

    assert oynat(senaryo, 260, isik)[1] == []


def test_durma_cizgisi_ogrenilmeden_ihlal_yazilmaz():
    isik = SahteIsik(kirmizi_bas=0.0, yesil_bas=30.0)
    _, ihl = oynat(lambda k: [(9, 100 + k * 15.0, 540)], 150, isik)
    assert ihl == []


def test_lamba_kutulari_disaridan_verilebilir():
    """Araç tespitindeki model lambaları da bulursa ışık için ayrı tespit çalışmaz."""
    from ihlal.isik import IsikDurumu
    d = IsikDurumu(model_yolu=None)
    kare = np.full((200, 200, 3), 25, np.uint8)
    kare[40:100, 80:104] = lamba((40, 40, 255))
    d.guncelle(kare, 0.0, kutular=np.array([[80.0, 40.0, 104.0, 100.0]]))
    assert d.durum == "kirmizi" and d.lambalar[0][0] == (80, 40, 104, 100)
    d.guncelle(kare, 0.1, kutular=np.empty((0, 4)))
    assert d.lambalar == []


def test_yanip_sonen_isik_kirmizi_sayilmaz():
    """Arızalı / flaşör ışık: kırmızı ~1 sn aralıkla yanıp sönüyorsa ihlal yazılmaz."""
    from ihlal.isik import IsikDurumu
    d = IsikDurumu(model_yolu=None)
    yanik = np.full((200, 200, 3), 25, np.uint8)
    yanik[40:100, 80:104] = lamba((40, 40, 255))
    sonuk = np.full((200, 200, 3), 25, np.uint8)
    kutu = np.array([[80.0, 40.0, 104.0, 100.0]])
    for k in range(100):                       # 10 sn: 1 sn yanık, 1 sn sönük
        d.guncelle(yanik if (k // 10) % 2 == 0 else sonuk, k / 10, kutular=kutu)
    assert d.flasor(9.9) and d.kirmizi_suresi(9.9) == 0.0
    # sürekli kırmızı: flaşör değil
    s = IsikDurumu(model_yolu=None)
    for k in range(100):
        s.guncelle(yanik, k / 10, kutular=kutu)
    assert not s.flasor(9.9) and s.kirmizi_suresi(9.9) > 9.0
