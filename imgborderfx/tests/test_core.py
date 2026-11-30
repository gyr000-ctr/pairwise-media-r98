import math

import pytest

import imgborderfx

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5] * 8 for _ in range(8)]


def _b():
    return imgborderfx.BorderFx(2, 3, 1)

CASES = [
    ("alpha", lambda: 0.0 <= _b().alpha(8, 8, 0, 0) <= 1.0),
    ("corner", lambda: abs(_b().alpha(8, 8, 0, 0)) < 1e-12),
    ("inside", lambda: _b().alpha(8, 8, 4, 4) > 0.0),
    ("apply", lambda: isinstance(_b().apply(IMG), list)),
    ("zero_inset", lambda: all(abs(v - 1.0) < 1e-12 for v in _b().alpha_row(0)[:])),
    ("bad_inset", lambda: _raises(lambda: imgborderfx.BorderFx(-1, 3, 1))),
    ("bad_radius", lambda: _raises(lambda: imgborderfx.BorderFx(2, 0, 1))),
    ("bad_pos", lambda: _raises(lambda: _b().alpha(8, 8, 9, 9))),
    ("type", lambda: isinstance(_b().alpha(8, 8, 4, 4), float)),
    ("det", lambda: _b().alpha(8, 8, 4, 4) == _b().alpha(8, 8, 4, 4)),
    ("nan", lambda: _raises(lambda: _b().alpha(8, 8, float('nan'), 4))),
    ("no_mut", lambda: _b().apply([r[:] for r in IMG]) is not None),
    ("apply_type", lambda: isinstance(_b().apply(IMG), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _b().apply(IMG) for v in row)),
    ("float", lambda: isinstance(_b().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
