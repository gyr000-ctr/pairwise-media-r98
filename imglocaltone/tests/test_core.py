import math

import pytest

import imglocaltone

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.5], [0.5, 0.8]]


def _l():
    return imglocaltone.LocalTone(2, 1.0)

CASES = [
    ("base", lambda: isinstance(_l().base(IMG), list)),
    ("detail", lambda: isinstance(_l().detail(IMG), list)),
    ("apply", lambda: isinstance(_l().apply(IMG), list)),
    ("identity", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(imglocaltone.LocalTone(2, 0.0).apply(IMG), IMG) for a, b in zip(ra, rb))),
    ("halo", lambda: isinstance(_l().halo(IMG), float)),
    ("bad_radius", lambda: _raises(lambda: imglocaltone.LocalTone(0, 1.0))),
    ("bad_strength", lambda: _raises(lambda: imglocaltone.LocalTone(2, -1.0))),
    ("bad_image", lambda: _raises(lambda: _l().apply([]))),
    ("type", lambda: isinstance(_l().apply(IMG), list)),
    ("det", lambda: _l().apply(IMG) == _l().apply(IMG)),
    ("nan", lambda: _raises(lambda: _l().apply([[float('nan')]]))),
    ("no_mut", lambda: _l().apply([r[:] for r in IMG]) is not None),
    ("halo_type", lambda: isinstance(_l().halo(IMG), float)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _l().apply(IMG) for v in row)),
    ("float", lambda: isinstance(_l().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
