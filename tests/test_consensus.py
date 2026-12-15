"""Global grid konsensüsü: şans eseri uyum kesin konsensüs sayılmamalı."""

from tilescribe.detect.grid import compute_grid_consensus
from tilescribe.detect.grid.consensus import _fits_tile


def test_ada_tile_katindan_buyukse_uymaz():
    """CC kırpması adayı yalnız küçültür; katın üstündeki boyut kanıt değildir.

    207 = 17*12 + 3: iki yönlü ±3 tolerans bunu 12'nin katı sayıyordu.
    """
    assert not _fits_tile(207, 226, 12)[0]
    assert not _fits_tile(96, 98, 12)[0]
    # Kırpılmış (küçük) ada hâlâ uyar: 191 → 192
    assert _fits_tile(64, 191, 64)[0]


def test_daginik_arayuz_atlasi_kucuk_tileya_bolunmez():
    """PixelRace arayüz parçalarından kurulmuş dağınık atlasın ada boyutları.

    Önceden T=12, 8/8 uyum, decisive=True çıkıyor ve paneller/butonlar 12px
    karelere bölünüyordu (952 belirsiz tile).
    """
    adalar = [
        (207, 226), (96, 108), (96, 108), (26, 13), (16, 9),
        (28, 14), (96, 108), (96, 98), (207, 154), (96, 98), (96, 98),
    ]
    c = compute_grid_consensus(adalar, 500, 420)
    assert not (c.status == "ok" and c.decisive and c.tile_size == 12), c
