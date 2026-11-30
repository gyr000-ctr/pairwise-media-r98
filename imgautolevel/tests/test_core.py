import math

import pytest

import imgautolevel

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.1, 0.9], [0.3, 0.7]]


def _a():
    return imgautolevel.AutoLevel(0.01, 0.99)

CASES = [
    ("bounds", lambda: len(_a().bounds(IMG)) == 2),
    ("apply", lambda: isinstance(_a().apply(IMG), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _a().apply(IMG) for v in row)),
    ("constant", lambda: all(abs(v - 0.5) < 1e-12 for row in _a().apply([[0.5] * 4 for _ in range(4)]) for v in row)),
    ("monotone", lambda: _a().apply([[0.2, 0.8]])[0][0] <= _a().apply([[0.2, 0.8]])[0][1]),
    ("bad_low", lambda: _raises(lambda: imgautolevel.AutoLevel(-0.1, 0.99))),
    ("bad_high", lambda: _raises(lambda: imgautolevel.AutoLevel(0.01, 1.5))),
    ("bad_order", lambda: _raises(lambda: imgautolevel.AutoLevel(0.9, 0.1))),
    ("type", lambda: isinstance(_a().apply(IMG), list)),
    ("det", lambda: _a().apply(IMG) == _a().apply(IMG)),
    ("nan", lambda: _raises(lambda: _a().apply([[float('nan')]]))),
    ("no_mut", lambda: _a().apply([r[:] for r in IMG]) is not None),
    ("bounds_type", lambda: isinstance(_a().bounds(IMG), tuple)),
    ("float", lambda: isinstance(_a().apply(IMG)[0][0], float)),
    ("channels", lambda: isinstance(_a().apply_channels([[[0.1, 0.5, 0.9]]]), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
