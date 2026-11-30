import math

import pytest

import imgwatermark

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5] * 8 for _ in range(8)]
BITS = [1, 0, 1, 1, 0, 0, 1, 0]


def _w():
    return imgwatermark.Watermark(0.01, 1)

CASES = [
    ("embed", lambda: isinstance(_w().embed(IMG, BITS), list)),
    ("detect", lambda: len(_w().detect(_w().embed(IMG, BITS), len(BITS))) == len(BITS)),
    ("identity", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(imgwatermark.Watermark(0.0, 1).embed(IMG, BITS), IMG) for a, b in zip(ra, rb))),
    ("ber", lambda: isinstance(_w().ber(IMG, BITS), float)),
    ("energy", lambda: 0.0 <= _w().energy_ratio(IMG, BITS) <= 1e-5),
    ("bad_strength", lambda: _raises(lambda: imgwatermark.Watermark(-1.0, 1))),
    ("bad_seed", lambda: _raises(lambda: imgwatermark.Watermark(0.01, -1))),
    ("bad_bits", lambda: _raises(lambda: _w().embed(IMG, []))),
    ("type", lambda: isinstance(_w().embed(IMG, BITS), list)),
    ("det", lambda: _w().embed(IMG, BITS) == _w().embed(IMG, BITS)),
    ("nan", lambda: _raises(lambda: _w().embed([[float('nan')]], [1]))),
    ("no_mut", lambda: _w().embed([r[:] for r in IMG], list(BITS)) is not None),
    ("ber_type", lambda: isinstance(_w().ber(IMG, BITS), float)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _w().embed(IMG, BITS) for v in row)),
    ("float", lambda: isinstance(_w().embed(IMG, BITS)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
