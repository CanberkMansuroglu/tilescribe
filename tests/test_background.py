"""Arka plan rengi tespiti: kenara değen sprite arka plan sanılmamalı."""

import numpy as np

from tilescribe.image_utils import detect_background_color


def _bos(h: int, w: int) -> np.ndarray:
    return np.zeros((h, w, 4), dtype=np.uint8)


def test_seffaf_sheette_kenara_degen_beyaz_sprite_arka_plan_degil():
    """Kenarın çoğu şeffafken tek bir sprite'ın değdiği renk arka plan değildir.

    Önceden baskınlık yalnız opak kenar piksellerine göre ölçülüyordu: alt kenara
    değen beyaz panel → kenardaki opak piksellerin %100'ü beyaz → beyaz arka plan
    sayılıyor, panel içerik maskesinden silinip hiç blok çıkmıyordu.
    """
    arr = _bos(120, 200)
    arr[60:120, 10:110] = (255, 255, 255, 255)  # alt kenara değen beyaz sprite
    assert detect_background_color(arr) is None


def test_opak_duz_arka_plan_hala_bulunur():
    arr = _bos(120, 200)
    arr[:, :] = (0, 0, 0, 255)  # siyah zemin
    arr[30:60, 30:60] = (200, 80, 40, 255)  # içerik
    assert detect_background_color(arr) == (0, 0, 0)
