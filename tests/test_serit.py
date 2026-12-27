"""Şerit çizgisi bulma ve sürekli çizgi geçiş kuralı (sentetik görüntü ve yollar)."""

import cv2
import numpy as np

from ihlal import IhlalMotoru, Iz
from ihlal.serit import SeritIzleyici, cizgileri_bul

BOY = 100.0   # araç köşegeni (px)
FPS = 10.0


def yol_goruntusu(arac_kutusu=None):
    """Gri asfalt; y=400'de sürekli, y=600'de kesikli beyaz çizgi (yatay)."""
    img = np.full((1000, 1600, 3), 70, np.uint8)
    rng = np.random.default_rng(0)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    cv2.line(img, (50, 400), (1550, 400), (235, 235, 235), 5)
    for x in range(50, 1550, 200):               # 80 px çizgi (0,8 boy), 120 px boşluk
        cv2.line(img, (x, 600), (x + 80, 600), (235, 235, 235), 5)
    if arac_kutusu is not None:
        x1, y1, x2, y2 = arac_kutusu
        cv2.rectangle(img, (x1, y1), (x2, y2), (250, 250, 250), -1)   # beyaz araç
    return img


def test_surekli_ve_kesikli_ayrilir():
    cz = cizgileri_bul(yol_goruntusu(), BOY)
    surekli = [c for c in cz if c.surekli]
    kesikli = [c for c in cz if not c.surekli]
    assert len(surekli) == 1
    assert abs(surekli[0].p1[1] - 400) < 4 and surekli[0].uzunluk > 1400
    assert len(kesikli) >= 6
    assert all(abs((c.p1[1] + c.p2[1]) / 2 - 600) < 4 for c in kesikli)


def test_uzerinde_arac_olan_surekli_cizgi_bolunmez():
    # Beyaz araç sürekli çizginin üstünde: maskelenince çizgi ikiye bölünür,
    # parçalar araç kutusu üzerinden yeniden birleştirilmeli.
    kutu = (700, 360, 790, 440)
    cz = cizgileri_bul(yol_goruntusu(kutu), BOY, arac_kutulari=[kutu])
    surekli = [c for c in cz if c.surekli]
    assert len(surekli) == 1 and surekli[0].uzunluk > 1400


def test_kesikli_cizgiler_arac_olmadan_birlesmez():
    cz = cizgileri_bul(yol_goruntusu(), BOY, arac_kutulari=[(5, 5, 20, 20)])
    assert sum(c.surekli for c in cz) == 1


def test_beyaz_arac_cizgi_sanilmaz():
    img = np.full((600, 800, 3), 70, np.uint8)
    cv2.rectangle(img, (300, 250), (390, 300), (250, 250, 250), -1)
    assert cizgileri_bul(img, BOY) == []


# ---------------- geçiş kuralı ----------------

def motor_ve_serit():
    s = SeritIzleyici()
    s.guncelle(yol_goruntusu(), np.eye(3), 0.0, BOY, zorla=True)
    return IhlalMotoru(serit=s), s


def oynat(motor, yol, t0=0.0):
    ihl = []
    goruntu = yol_goruntusu()   # her karede yeniden üretmek testleri çok yavaşlatıyor
    for i, (x, y) in enumerate(yol):
        t = t0 + i / FPS
        motor.serit.guncelle(goruntu, np.eye(3), t, BOY)   # çizgi hafızası tazelensin
        iz = Iz(1, (x - 40, y - 20, x + 40, y + 20), (x, y), BOY)
        ihl += motor.guncelle(t, f"{i}.jpg", [iz])
    return ihl


def serit_degistiren(y0, y1, sure_s=4.0, hiz_boy_s=4.0):
    """Sola-sağa ilerlerken y0'dan y1'e yumuşak şerit değiştiren araç."""
    n = int(sure_s * FPS) + 30
    yol = []
    for k in range(n):
        x = 60 + hiz_boy_s * BOY / FPS * k * 0.3
        oran = np.clip((k - 15) / (sure_s * FPS), 0, 1)
        yol.append((x, y0 + (y1 - y0) * (3 * oran ** 2 - 2 * oran ** 3)))
    return yol


def test_surekli_cizgiyi_gecen_arac_ihlal():
    motor, _ = motor_ve_serit()
    ihl = oynat(motor, serit_degistiren(330, 470))
    assert [i.tur for i in ihl] == ["serit_ihlali"]


def test_kesikli_cizgiyi_gecen_arac_ihlal_degil():
    motor, _ = motor_ve_serit()
    assert oynat(motor, serit_degistiren(530, 670)) == []


def test_cizgiye_paralel_giden_arac_ihlal_degil():
    motor, _ = motor_ve_serit()
    yol = [(60 + 12 * k, 360 + 3 * np.sin(k / 3)) for k in range(80)]   # çizgiye 0,4 boy yakın, titrek
    assert oynat(motor, yol) == []


def test_cizgiyi_dik_gecen_arac_ihlal_degil():
    # Durma çizgisi / yaya geçidi gibi: araç çizgiyi dik geçiyor, şerit değiştirmiyor
    motor, _ = motor_ve_serit()
    yol = [(800, 200 + 6 * k) for k in range(80)]
    assert oynat(motor, yol) == []


def test_tek_aramada_gorulen_cizgi_kullanilmaz():
    s = SeritIzleyici()
    s.guncelle(yol_goruntusu(), np.eye(3), 0.0, BOY, zorla=True)
    assert s.surekli_cizgiler_ref() == []          # henüz doğrulanmadı
    s.guncelle(yol_goruntusu(), np.eye(3), 0.4, BOY, zorla=True)
    assert len(s.surekli_cizgiler_ref()) == 1      # ikinci aramada aynı yerde: tek kayıt


def test_kucuk_araclarda_serit_kurali_kapali():
    # Araçlar 20 px: kesikli çizgi boşlukları seçilemez, kural devre dışı
    s = SeritIzleyici()
    s.guncelle(yol_goruntusu(), np.eye(3), 0.0, 20.0, zorla=True)
    assert s.yetersiz_cozunurluk
    assert not s.gecis((400, 330), (700, 470), 20.0)


def test_cizgi_ustunde_salinan_arac_ihlal_degil():
    # Merkez çizginin iki yanına 0,05 boy salınıyor: "açıkça geçti" sayılmamalı
    motor, _ = motor_ve_serit()
    yol = [(60 + 12 * k, 400 + 5 * (-1) ** k) for k in range(80)]
    assert oynat(motor, yol) == []


def test_yol_disindaki_cizgi_atilir():
    """Sabit kamera: gökyüzündeki ince parlak yapı (direk) sürekli çizgi sayılmaz."""
    import numpy as np
    from ihlal.serit import SeritIzleyici
    kare = np.full((400, 600, 3), 60, np.uint8)
    kare[50:54, 100:500] = 255      # gökyüzünde direk
    kare[300:304, 100:500] = 255    # yolda çizgi
    yol = np.zeros((100, 150), np.uint8)
    yol[60:100] = 255               # karenin alt kısmı yol
    s = SeritIzleyici()
    s.yol_maskesi = lambda h, w: yol
    M = np.eye(3)
    for k in range(4):
        s.guncelle(kare, M, k * 0.1, 60.0, zorla=True)
    cizgiler = s.surekli_cizgiler_ref()
    assert len(cizgiler) == 1 and abs(cizgiler[0][0][1] - 302) < 4
    # yol haritası henüz yoksa hiçbir çizgi kabul edilmez
    s2 = SeritIzleyici()
    s2.yol_maskesi = lambda h, w: None
    for k in range(4):
        s2.guncelle(kare, M, k * 0.1, 60.0, zorla=True)
    assert s2.surekli_cizgiler_ref() == []


def test_donen_aracin_kirisi_cizgiyi_kesse_de_ihlal_degil():
    """Araç kenar çizgisinin ucundan dolanır: düz kiriş çizgiyi keser, gerçek yol kesmez."""
    import numpy as np
    from ihlal.serit import SeritIzleyici, _HafizaCizgisi
    s = SeritIzleyici()
    s._hafiza = [_HafizaCizgisi(0.0, np.array([0.0, 100.0]), np.array([400.0, 100.0]), gorulme=3)]
    s._sahne_boy_ref = 60.0
    # çizginin üstünden sağa gider, ucunu (x=400) geçince aşağı döner, altından sola döner
    yol = [(100, 70), (250, 70), (430, 70), (470, 100), (430, 130), (250, 130), (120, 130)]
    assert s.gecis(yol[0], yol[-1], 60.0) is False          # kiriş çizgiye paralel değil: zaten elenir
    yol2 = [(150, 60), (300, 75), (440, 85), (470, 105), (455, 125), (380, 140)]
    assert s.gecis(yol2[0], yol2[-1], 60.0, yol=yol2) is False
    # gerçekten çizgiyi geçen (şerit değiştiren) araç
    yol3 = [(50, 80), (150, 90), (250, 100), (350, 115), (390, 125)]
    assert s.gecis(yol3[0], yol3[-1], 60.0, yol=yol3) is True
