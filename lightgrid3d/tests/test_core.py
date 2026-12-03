import math

import pytest

import lightgrid3d

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _l():
    return lightgrid3d.LightGrid3D((4, 4, 4), 1.0)

CASES = [
    ("add", lambda: isinstance(_l().add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0), bool)),
    ("at", lambda: (_l().add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0), _l().at(0, 0, 0) > 0.0)[1]),
    ("empty", lambda: abs(_l().at(3, 3, 3)) < 1e-12),
    ("energy", lambda: (_l().add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0), isinstance(_l().energy(), float))[1]),
    ("border", lambda: (_l().add(((3.0, 3.0, 3.0), (4.0, 4.0, 4.0)), 1.0), _l().at(3, 3, 3) > 0.0)[1]),
    ("bad_dims", lambda: _raises(lambda: lightgrid3d.LightGrid3D((0, 4, 4), 1.0))),
    ("bad_cell", lambda: _raises(lambda: lightgrid3d.LightGrid3D((4, 4, 4), 0.0))),
    ("bad_box", lambda: _raises(lambda: _l().add(((0.0, 0.0), (1.0, 1.0, 1.0)), 1.0))),
    ("type", lambda: isinstance(_l().add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0), bool)),
    ("det", lambda: (_l().add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0), _l().at(0, 0, 0)) == (_l().add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0), _l().at(0, 0, 0))),
    ("nan", lambda: _raises(lambda: _l().add(((float('nan'), 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0))),
    ("no_mut", lambda: _l().add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0) is not None),
    ("at_type", lambda: isinstance(_l().at(0, 0, 0), float)),
    ("en_type", lambda: isinstance(_l().energy(), float)),
    ("float", lambda: isinstance(_l().at(1, 1, 1), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
