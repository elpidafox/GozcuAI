"""video_ac: donanımla çözme denenir, olmazsa yazılıma düşer; kareler baştan okunur."""

import cv2
import numpy as np

from ihlal.kaynak import KareKaynagi, video_ac


def video_yaz(yol, n=12):
    y = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(n):
        y.write(np.full((120, 160, 3), i * 20, np.uint8))
    y.release()


def test_video_ac_ilk_kareden_baslar(tmp_path):
    yol = tmp_path / "v.mp4"
    video_yaz(yol)
    for donanim in (True, False):
        cap = video_ac(str(yol), donanim=donanim)
        ok, kare = cap.read()
        assert ok and kare.shape == (120, 160, 3) and kare.mean() < 10   # ilk kare (siyah)
        cap.release()


def test_kare_kaynagi_atlayarak_okur(tmp_path):
    yol = tmp_path / "v.mp4"
    video_yaz(yol)
    kareler = list(KareKaynagi(str(yol), atla=4))
    assert len(kareler) == 3
    assert [round(t, 1) for _, _, t in kareler] == [0.0, 0.4, 0.8]
    assert kareler[1][1].mean() > kareler[0][1].mean()


def test_sahne_kesmesi():
    import cv2
    import numpy as np
    from ihlal.kaynak import kucuk_gri, sahne_kesildi
    rng = np.random.default_rng(0)
    # iri bloklu, yüksek karşıtlıklı sahne (yol, bina, gökyüzü gibi)
    a = cv2.resize(rng.integers(0, 255, (9, 16, 3), dtype=np.uint8), (640, 360),
                   interpolation=cv2.INTER_NEAREST)
    b = a.copy()
    b[150:190, 300:350] = 255                       # geçen araç: kesme değil
    assert not sahne_kesildi(kucuk_gri(a), kucuk_gri(b))
    assert not sahne_kesildi(kucuk_gri(a), kucuk_gri(cv2.convertScaleAbs(a, alpha=0.7, beta=20)))
    yakin = cv2.resize(a[100:220, 200:420], (640, 360))   # yakınlaştırma
    assert sahne_kesildi(kucuk_gri(a), kucuk_gri(yakin))
    duz = np.full_like(a, 90)
    assert not sahne_kesildi(kucuk_gri(duz), kucuk_gri(duz))
