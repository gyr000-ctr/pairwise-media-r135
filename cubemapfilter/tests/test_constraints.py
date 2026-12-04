"""题面硬约束的独立验收测试（与 test_core.py 的冒烟用例互补）。

几何映射/双线性 oracle 在本文件内独立书写，不调用包内的几何或采样函数，
只通过公开 API（CubeFilter / 导出的异常类型）观测行为。

运行：cd cubemapfilter && python -m pytest tests -q
"""
import math
import random
import time

import pytest

import cubemapfilter
from cubemapfilter import CubeFilter


# ---------------------------------------------------------------------------
# 独立 oracle：标准 OpenGL 立方体面映射（与实现同源约定、分别书写）
# ---------------------------------------------------------------------------
def _oracle_dir(f, u, v):
    a = 2.0 * u - 1.0
    b = 2.0 * v - 1.0
    table = {
        0: (1.0, -b, -a),
        1: (-1.0, -b, a),
        2: (a, 1.0, b),
        3: (a, -1.0, -b),
        4: (a, -b, 1.0),
        5: (-a, -b, -1.0),
    }
    return table[f]


def _oracle_face(x, y, z):
    if abs(x) >= abs(y) and abs(x) >= abs(z):
        return 0 if x > 0 else 1
    if abs(y) >= abs(z):
        return 2 if y > 0 else 3
    return 4 if z > 0 else 5


def _oracle_uv(f, d):
    x, y, z = d
    if f == 0:
        a, b = -z / x, -y / x
    elif f == 1:
        a, b = z / (-x), -y / (-x)
    elif f == 2:
        a, b = x / y, z / y
    elif f == 3:
        a, b = x / (-y), -z / (-y)
    elif f == 4:
        a, b = x / z, -y / z
    else:
        a, b = -x / (-z), -y / (-z)
    return 0.5 * (a + 1.0), 0.5 * (b + 1.0)


def _oracle_bilinear(face, u, v):
    n = len(face)
    fx = min(max(u * (n - 1), 0.0), float(n - 1))
    fv = min(max(v * (n - 1), 0.0), float(n - 1))
    c0, r0 = int(math.floor(fx)), int(math.floor(fv))
    c1, r1 = min(c0 + 1, n - 1), min(r0 + 1, n - 1)
    tx, ty = fx - c0, fv - r0
    return (
        face[r0][c0] * (1 - tx) * (1 - ty)
        + face[r0][c1] * tx * (1 - ty)
        + face[r1][c0] * (1 - tx) * ty
        + face[r1][c1] * tx * ty
    )


def _oracle_sample_original(orig, d):
    norm = math.sqrt(sum(c * c for c in d))
    d = tuple(c / norm for c in d)
    f = _oracle_face(*d)
    u, v = _oracle_uv(f, d)
    return _oracle_bilinear(orig[f], u, v)


def _fibonacci(count):
    pts = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(count):
        y = 1.0 - 2.0 * (i + 0.5) / count
        r = math.sqrt(max(0.0, 1.0 - y * y))
        th = golden * i
        pts.append((r * math.cos(th), y, r * math.sin(th)))
    return pts


# 12 条棱的独立对应表：(A面, A边界, B面, B边界, B参数是否反向)
# 边界 ("u", k) 表示 u=k、v 为参数 t；("v", k) 表示 v=k、u 为参数 t。
_EDGES = [
    (0, ("u", 0), 4, ("u", 1), False),
    (0, ("u", 1), 5, ("u", 0), False),
    (0, ("v", 0), 2, ("u", 1), True),
    (0, ("v", 1), 3, ("u", 1), False),
    (1, ("u", 0), 5, ("u", 1), False),
    (1, ("u", 1), 4, ("u", 0), False),
    (1, ("v", 0), 2, ("u", 0), False),
    (1, ("v", 1), 3, ("u", 0), True),
    (2, ("v", 0), 5, ("v", 0), True),
    (2, ("v", 1), 4, ("v", 0), False),
    (3, ("v", 0), 4, ("v", 1), False),
    (3, ("v", 1), 5, ("v", 1), True),
]


def _border_uv(border, t):
    kind, fixed = border
    return (float(fixed), t) if kind == "u" else (t, float(fixed))


@pytest.fixture(scope="module")
def cf():
    return CubeFilter(4)


# ---------------------------------------------------------------------------
# 1. 面边界采样方向连续：相邻方向差 <= 1e-6（实测 ~1e-16）
# ---------------------------------------------------------------------------
def test_boundary_directions_continuous(cf):
    worst = 0.0
    for ea, ba, eb, bb, reverse in _EDGES:
        for i in range(101):
            t = i / 100.0
            tb = 1.0 - t if reverse else t
            ua, va = _border_uv(ba, t)
            ub, vb = _border_uv(bb, tb)
            da = cf.face_direction(ea, ua, va)
            db = cf.face_direction(eb, ub, vb)
            oa = _oracle_dir(ea, ua, va)
            for k in range(3):
                worst = max(worst, abs(da[k] - db[k]), abs(da[k] - oa[k]))
    assert worst <= 1e-6, worst
    assert worst <= 1e-12, worst  # 规范映射逐分量一致


def test_boundary_pairs_helper_complete(cf):
    pairs = cf.boundary_direction_pairs(steps=16)
    assert len(pairs) == 24 * 17
    assert max(max(abs(a[k] - b[k]) for k in range(3)) for a, b in pairs) <= 1e-12


# ---------------------------------------------------------------------------
# 2. 粗糙度 0 退化为原图：与独立双线性 oracle 差 <= 1e-9
# ---------------------------------------------------------------------------
def test_zero_rough_matches_original_oracle(cf):
    orig = cf.original()
    dirs = _fibonacci(200) + [(0.0, 0.0, 1.0), (0.3, 0.2, 0.9), (1.0, 1.0, 0.0),
                              (-1.0, 0.3, 0.7), (0.0, 0.0, -1.0)]
    worst = max(abs(cf.sample(d, 0.0) - _oracle_sample_original(orig, d)) for d in dirs)
    assert worst <= 1e-9, worst


def test_zero_layer_is_original_copy(cf):
    orig = cf.original()
    layer0 = cf.layer(0)
    assert layer0 == orig
    layer0[0][0][0] = -999.0  # 返回深拷贝，不得污染实例
    assert cf.original()[0][0][0] != -999.0


def test_injected_faces_zero_rough_exact():
    custom = [[[float(f)] * 4 for _ in range(4)] for f in range(6)]
    c = CubeFilter(2, faces=custom)
    for f, d in enumerate([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                           (0, 0, 1), (0, 0, -1)]):
        assert abs(c.sample(d, 0.0) - f) < 1e-12


# ---------------------------------------------------------------------------
# 3. 粗糙度增大方差单调下降（分层严格递减；variance(r) 单调不增）
# ---------------------------------------------------------------------------
def test_layer_variances_strictly_decrease(cf):
    vs = [cf.layer_variance(k) for k in range(cf.levels())]
    assert all(vs[i] > vs[i + 1] for i in range(len(vs) - 1)), vs


@pytest.mark.parametrize("r", [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
def test_variance_monotone(cf, r):
    rs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    vs = [cf.variance(x) for x in rs]
    assert all(vs[i] >= vs[i + 1] - 1e-12 for i in range(len(vs) - 1)), vs
    assert cf.variance(0.0) > cf.variance(0.5) > cf.variance(1.0)


def test_sample_output_variance_decreases(cf):
    dirs = _fibonacci(400)
    vals = []
    for r in (0.0, 0.33, 0.66, 1.0):
        samples = [cf.sample(d, r) for d in dirs]
        m = sum(samples) / len(samples)
        vals.append(sum((v - m) ** 2 for v in samples) / len(samples))
    assert all(vals[i] > vals[i + 1] for i in range(3)), vals


# ---------------------------------------------------------------------------
# 4. 六面权重和为 1（<=1e-12），类型/连续性契约
# ---------------------------------------------------------------------------
def test_weights_sum_to_one(cf):
    rng = random.Random(20261204)
    dirs = _fibonacci(120) + [(0.3, 0.2, 0.9), (0.1, 0.1, 0.1), (0.0, 0.0, 1.0),
                              (1.0, 1.0, 0.0)]
    dirs += [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(100)]
    worst = 0.0
    for d in dirs:
        w = cf.weights(d)
        assert isinstance(w, list) and len(w) == 6
        assert all(isinstance(x, float) for x in w)
        worst = max(worst, abs(sum(w) - 1.0))
    assert worst <= 1e-12, worst


def test_weights_axis_and_edge(cf):
    assert cf.weights((0, 0, 1))[4] == 1.0
    w = cf.weights((1, 1, 0))
    assert abs(w[0] - 0.5) < 1e-12 and abs(w[2] - 0.5) < 1e-12


# ---------------------------------------------------------------------------
# 5. 性能：1 万次采样 <= 700 ms（最好值，留足机器负载余量）
# ---------------------------------------------------------------------------
def test_10k_samples_under_700ms(cf):
    dirs = _fibonacci(10000)
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        acc = 0.0
        for d in dirs:
            acc += cf.sample(d, 0.5)
        best = min(best, (time.perf_counter() - t0) * 1000.0)
        assert math.isfinite(acc)
    assert best < 700.0, "best=%.1f ms" % best


# ---------------------------------------------------------------------------
# 6. 非法面索引与非法粗糙度：可区分的异常类型，均兼容 ValueError
# ---------------------------------------------------------------------------
def test_distinct_error_types():
    assert issubclass(cubemapfilter.InvalidFaceIndexError, ValueError)
    assert issubclass(cubemapfilter.InvalidRoughnessError, ValueError)
    assert cubemapfilter.InvalidFaceIndexError is not cubemapfilter.InvalidRoughnessError
    assert issubclass(cubemapfilter.InvalidFaceIndexError, cubemapfilter.CubeFilterError)
    assert issubclass(cubemapfilter.InvalidRoughnessError, cubemapfilter.CubeFilterError)
    # 顶层导出别名
    assert cubemapfilter.InvalidFaceError is cubemapfilter.InvalidFaceIndexError
    assert cubemapfilter.BadRoughnessError is cubemapfilter.InvalidRoughnessError


@pytest.mark.parametrize("bad_face", [9, -1, 6, 100])
def test_invalid_face_index_raises_distinct(cf, bad_face):
    with pytest.raises(cubemapfilter.InvalidFaceIndexError):
        cf.face_direction(bad_face, 0.5, 0.5)
    with pytest.raises(cubemapfilter.InvalidFaceIndexError):
        cf.sample_face(bad_face, 0.5, 0.5)
    with pytest.raises(cubemapfilter.InvalidFaceIndexError):
        cf.get_face(bad_face)


@pytest.mark.parametrize("bad_rough", [1.5, -0.1, float("nan"), float("inf"), "x", None])
def test_invalid_roughness_raises_distinct(cf, bad_rough):
    with pytest.raises(cubemapfilter.InvalidRoughnessError):
        cf.sample((0.0, 0.0, 1.0), bad_rough)
    with pytest.raises(cubemapfilter.InvalidRoughnessError):
        cf.variance(bad_rough)
    with pytest.raises(cubemapfilter.InvalidRoughnessError):
        cf.smooth(bad_rough)


def test_invalid_levels_and_direction(cf):
    with pytest.raises(cubemapfilter.InvalidLevelsError):
        CubeFilter(0)
    with pytest.raises(ValueError):
        CubeFilter(-3)
    with pytest.raises(cubemapfilter.InvalidDirectionError):
        cf.sample((0.0, 0.0), 0.0)
    with pytest.raises(cubemapfilter.InvalidDirectionError):
        cf.sample((float("nan"), 0.0, 0.0), 0.0)
    with pytest.raises(cubemapfilter.InvalidDirectionError):
        cf.weights((0.0, 0.0, 0.0))


def test_failed_call_keeps_instance_usable(cf):
    before = cf.sample((0.0, 0.0, 1.0), 0.5)
    with pytest.raises(ValueError):
        cf.sample((0.0, 0.0, 1.0), 2.0)
    assert cf.sample((0.0, 0.0, 1.0), 0.5) == before


# ---------------------------------------------------------------------------
# 7. 确定性 / 类型契约 / 输入不被修改
# ---------------------------------------------------------------------------
def test_determinism_across_instances():
    a, b = CubeFilter(4), CubeFilter(4)
    for d in _fibonacci(48):
        for r in (0.0, 0.37, 0.5, 0.83, 1.0):
            assert a.sample(d, r) == b.sample(d, r)
    assert a.variance(0.5) == b.variance(0.5)


def test_return_types(cf):
    assert isinstance(cf.levels(), int) and cf.levels() == 4
    assert isinstance(cf.sample((0.0, 0.0, 1.0), 0.5), float)
    assert isinstance(cf.variance(0.5), float)
    assert isinstance(cf.face_of((0.0, 0.0, 1.0)), int)
    assert cf.smooth(0.0) is True


def test_input_not_mutated():
    img = [[[0.25 * (r + c) for c in range(4)] for r in range(4)] for _ in range(6)]
    snap = [face[:] for face in img]
    CubeFilter(2, faces=img).sample((0.0, 0.0, 1.0), 0.5)
    assert img == snap
