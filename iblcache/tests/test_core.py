import math

import pytest

import iblcache

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _i():
    return iblcache.IblCache(3)

CASES = [
    ("update", lambda: isinstance(_i().update(0, 1.0), bool)),
    ("get", lambda: (_i().update(0, 1.0), _i().get(0) == 1.0)[1]),
    ("version", lambda: (_i().update(0, 1.0), _i().version() >= 1)[1]),
    ("invalidate", lambda: (_i().update(0, 1.0), _i().invalidated() <= 3)[1]),
    ("parent", lambda: (_i().update(0, 1.0), _i().version_of(2) >= _i().version_of(0))[1]),
    ("bad_levels", lambda: _raises(lambda: iblcache.IblCache(0))),
    ("bad_level", lambda: _raises(lambda: _i().update(9, 1.0))),
    ("bad_value", lambda: _raises(lambda: _i().update(0, float('nan')))),
    ("type", lambda: isinstance(_i().update(0, 1.0), bool)),
    ("det", lambda: (_i().update(0, 1.0), _i().get(0)) == (_i().update(0, 1.0), _i().get(0))),
    ("no_mut", lambda: _i().update(0, 1.0) is not None),
    ("get_type", lambda: (_i().update(0, 1.0), isinstance(_i().get(0), float))[1]),
    ("ver_type", lambda: (_i().update(0, 1.0), isinstance(_i().version(), int))[1]),
    ("inv_type", lambda: (_i().update(0, 1.0), isinstance(_i().invalidated(), int))[1]),
    ("clear", lambda: (_i().update(0, 1.0), _i().clear(), _i().version() == 0)[2]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
