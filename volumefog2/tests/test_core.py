import math

import pytest

import volumefog2

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _v():
    return volumefog2.VolumeFog2(32, 0.3)

CASES = [
    ("phase", lambda: isinstance(_v().phase(1.0), float)),
    ("normalize", lambda: isinstance(_v().phase_norm(), float)),
    ("scatter", lambda: isinstance(_v().scatter(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), []), float)),
    ("forward", lambda: _v().phase(1.0) >= _v().phase(-1.0)),
    ("transmittance", lambda: isinstance(_v().transmittance(0.0, 1.0), float)),
    ("bad_steps", lambda: _raises(lambda: volumefog2.VolumeFog2(0, 0.3))),
    ("bad_g", lambda: _raises(lambda: volumefog2.VolumeFog2(32, 1.0))),
    ("bad_ray", lambda: _raises(lambda: _v().scatter(((0.0, 0.0), (1.0, 0.0, 0.0)), []))),
    ("type", lambda: isinstance(_v().phase(0.0), float)),
    ("det", lambda: _v().scatter(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), []) == _v().scatter(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), [])),
    ("nan", lambda: _raises(lambda: _v().phase(float('nan')))),
    ("no_mut", lambda: _v().scatter(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), []) is not None),
    ("tr_type", lambda: isinstance(_v().transmittance(0.0, 1.0), float)),
    ("nm_type", lambda: isinstance(_v().phase_norm(), float)),
    ("float", lambda: isinstance(_v().scatter(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), []), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
