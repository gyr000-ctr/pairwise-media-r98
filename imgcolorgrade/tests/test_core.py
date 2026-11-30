import math

import pytest

import imgcolorgrade

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

C = (0.3, 0.5, 0.7)


def _c():
    return imgcolorgrade.ColorGrade((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)

CASES = [
    ("identity", lambda: all(abs(a - b) < 1e-12 for a, b in zip(_c().apply(C), C))),
    ("apply", lambda: isinstance(imgcolorgrade.ColorGrade((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0).apply(C), tuple)),
    ("sat", lambda: isinstance(imgcolorgrade.ColorGrade((0, 0, 0), (0, 0, 0), (0, 0, 0), 0.0).apply(C), tuple)),
    ("luma", lambda: abs(imgcolorgrade.ColorGrade((0, 0, 0), (0, 0, 0), (0, 0, 0), 0.0).luma(C) - _c().luma(C)) < 1e-6),
    ("linear", lambda: abs(_c().to_linear(1.0) - 1.0) < 1e-12),
    ("bad_sat", lambda: _raises(lambda: imgcolorgrade.ColorGrade((0, 0, 0), (0, 0, 0), (0, 0, 0), -1.0))),
    ("bad_wheel", lambda: _raises(lambda: imgcolorgrade.ColorGrade((2.0, 0, 0), (0, 0, 0), (0, 0, 0), 1.0))),
    ("bad_rgb", lambda: _raises(lambda: _c().apply((0.3, 0.5)))),
    ("type", lambda: isinstance(_c().apply(C), tuple)),
    ("det", lambda: _c().apply(C) == _c().apply(C)),
    ("nan", lambda: _raises(lambda: _c().apply((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _c().apply(C) is not None),
    ("luma_type", lambda: isinstance(_c().luma(C), float)),
    ("range", lambda: all(0.0 <= v <= 1.0 for v in imgcolorgrade.ColorGrade((0.3, 0.3, 0.3), (0, 0, 0), (0, 0, 0), 1.5).apply(C))),
    ("float", lambda: isinstance(_c().to_linear(0.5), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
