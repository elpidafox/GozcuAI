from egitim.istatistik import mcnemar, wilson


def test_wilson_bilinen_degerler():
    a, u = wilson(85, 201)
    assert round(a, 3) == 0.357 and round(u, 3) == 0.492
    a, u = wilson(0, 5)                    # hiç bulunamasa da üst sınır sıfır değil
    assert a == 0 and round(u, 3) == 0.434
    a, u = wilson(14, 14)
    assert round(u, 9) == 1 and round(a, 3) == 0.785


def test_mcnemar_kesin():
    m = mcnemar([True] * 9 + [False] * 33, [False] * 42)      # 9'a 0
    assert (m["yalniz_a"], m["yalniz_b"]) == (9, 0) and abs(m["p"] - 2 / 2 ** 9) < 1e-12
    m = mcnemar([True, False], [False, True])                  # 1'e 1: fark yok
    assert m["p"] == 1.0
    assert mcnemar([True], [True])["p"] == 1.0                 # ayrışan çift yok


def test_poisson_araligi_bilinen_degerler():
    from egitim.istatistik import poisson_araligi
    a, u = poisson_araligi(30)            # kesin (Garwood) aralık: 20,24 – 42,83
    assert abs(a - 20.24) < 0.01 and abs(u - 42.83) < 0.01
    a, u = poisson_araligi(0)
    assert a == 0 and abs(u - 3.689) < 0.001
