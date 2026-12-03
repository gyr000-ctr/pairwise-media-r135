import math

import pytest

import brdfpreint

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _b():
    return brdfpreint.BrdfPreint(16, 256)

CASES = [
    ("lookup", lambda: len(_b().lookup(0.5, 0.5)) == 2),
    ("integrate", lambda: len(_b().integrate(0.5, 0.5)) == 2),
    ("table", lambda: isinstance(_b().table(), list)),
    ("smooth", lambda: _b().lookup(0.0, 0.5)[1] >= 0.99 - 1e-9),
    ("monotone", lambda: _b().lookup(0.2, 0.5)[0] >= _b().lookup(0.9, 0.5)[0]),
    ("bad_size", lambda: _raises(lambda: brdfpreint.BrdfPreint(0, 256))),
    ("bad_samples", lambda: _raises(lambda: brdfpreint.BrdfPreint(16, 0))),
    ("bad_rough", lambda: _raises(lambda: _b().lookup(1.5, 0.5))),
    ("type", lambda: isinstance(_b().lookup(0.5, 0.5), tuple)),
    ("det", lambda: _b().lookup(0.5, 0.5) == _b().lookup(0.5, 0.5)),
    ("nan", lambda: _raises(lambda: _b().lookup(float('nan'), 0.5))),
    ("no_mut", lambda: _b().lookup(0.3, 0.3) is not None),
    ("tbl_type", lambda: isinstance(_b().table(), list)),
    ("int_type", lambda: isinstance(_b().integrate(0.3, 0.3), tuple)),
    ("float", lambda: isinstance(_b().lookup(0.4, 0.4)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
