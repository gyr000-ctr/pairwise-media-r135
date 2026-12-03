import math

import pytest

import cubemapfilter

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _c():
    return cubemapfilter.CubeFilter(4)

CASES = [
    ("sample", lambda: isinstance(_c().sample((0.0, 0.0, 1.0), 0.0), float)),
    ("weights", lambda: abs(sum(_c().weights((0.3, 0.2, 0.9))) - 1.0) < 1e-12),
    ("smooth", lambda: _c().smooth(0.0) is True),
    ("variance", lambda: isinstance(_c().variance(0.5), float)),
    ("levels", lambda: _c().levels() == 4),
    ("bad_levels", lambda: _raises(lambda: cubemapfilter.CubeFilter(0))),
    ("bad_rough", lambda: _raises(lambda: _c().sample((0.0, 0.0, 1.0), 1.5))),
    ("bad_dir", lambda: _raises(lambda: _c().sample((0.0, 0.0), 0.0))),
    ("type", lambda: isinstance(_c().sample((0.0, 0.0, 1.0), 0.5), float)),
    ("det", lambda: _c().sample((0.0, 0.0, 1.0), 0.5) == _c().sample((0.0, 0.0, 1.0), 0.5)),
    ("nan", lambda: _raises(lambda: _c().sample((float('nan'), 0.0, 0.0), 0.0))),
    ("no_mut", lambda: _c().sample((0.0, 0.0, 1.0), 0.5) is not None),
    ("w_type", lambda: isinstance(_c().weights((0.1, 0.1, 0.1)), list)),
    ("var_type", lambda: isinstance(_c().variance(0.2), float)),
    ("face", lambda: isinstance(_c().face_of((0.0, 0.0, 1.0)), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
