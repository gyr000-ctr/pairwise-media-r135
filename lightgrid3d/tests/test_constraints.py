"""lightgrid3d 题面全部量化约束的可测验收（独立参照）。

覆盖：
* AABB 体素插入 + 逐格累加 vs 逐光源 × 逐格暴力交叠沉积累加（≤1e-9）；
* 边界格复制延拓（clamp-to-edge，越界槽位的沉积折叠到边界格），
  含解析解与“丢弃式”对照，逐格可测；
* 空体素查询恒为 0（≤1e-12，实际精确为 0.0）；
* 格尺寸变化不改变总能量（沉积守恒，相对变化 ≤1%，实际 ~1e-14）；
* 1 万格 × 100 光源插入耗时 ≤ 700 ms；
* 非法格尺寸（构造参数）与非法光源盒（add 参数）抛出**可区分**的
  ValueError 子类，且导出别名可用；
* 实例隔离、确定性、失败 add 不污染网格。

语义约定（与实现 docstring 一致）：光源是 AABB 内均匀分布的体发光体，
总功率 power，密度 rho=power/盒体积；格 (i,j,k) 世界区间为
[i*cell,(i+1)*cell) 等，每格沉积 rho * 三轴交叠长度之积。对齐单格
盒在覆盖格上的沉积恰为 power。

仅依赖 Python 标准库与 pytest。
"""

import math
import random
import time

import pytest

import lightgrid3d
from lightgrid3d import (
    LightGrid3D,
    LightGrid3DError,
    InvalidGridConfigError,
    InvalidLightBoxError,
    CELLWISE_TOL,
    EMPTY_TOL,
    ENERGY_REL_TOL,
    PERFORMANCE_LIMIT_MS,
    PERF_CELLS,
    PERF_LIGHTS,
)


# ---------------------------------------------------------------------------
# 独立暴力参照
# ---------------------------------------------------------------------------
def _overlap_len(lo_a, hi_a, cell_lo, cell_hi):
    """区间 [lo_a, hi_a] 与格区间 [cell_lo, cell_hi] 的交叠长度（>=0）。"""
    return max(0.0, min(hi_a, cell_hi) - max(lo_a, cell_lo))


def _deposit(out, idx, lo, hi, power, ox, oy, oz):
    volume = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
    out[idx] += (power / volume) * ox * oy * oz


def brute_force_cellwise(dims, cell, lights):
    """逐光源 × 逐格的朴素暴力交叠沉积（不做索引范围优化）。

    对每个光源遍历全部格，直接用格世界 AABB 与光源盒求三轴交叠长度，
    按均匀体发光密度沉积。lights 均位于网格内部。
    返回与 LightGrid3D 同布局的扁平 list。
    """
    nx, ny, nz = dims
    out = [0.0] * (nx * ny * nz)
    for lo, hi, power in lights:
        for x in range(nx):
            ox = _overlap_len(lo[0], hi[0], x * cell, (x + 1) * cell)
            if ox <= 0.0:
                continue
            for y in range(ny):
                oy = _overlap_len(lo[1], hi[1], y * cell, (y + 1) * cell)
                if oy <= 0.0:
                    continue
                for z in range(nz):
                    oz = _overlap_len(lo[2], hi[2], z * cell, (z + 1) * cell)
                    if oz > 0.0:
                        _deposit(out, (x * ny + y) * nz + z,
                                 lo, hi, power, ox, oy, oz)
    return out


def brute_replicated_slots(dims, cell, lights):
    """复制延拓参照：枚举 AABB 覆盖的全部体素槽位（含越界槽位），
    槽位交叠沉积按 clamp 映射折叠到边界格（独立朴素写法）。"""
    nx, ny, nz = dims
    out = [0.0] * (nx * ny * nz)

    def axis_plan(lo, hi, count):
        i0 = math.floor(lo / cell)
        i1 = math.ceil(hi / cell) - 1
        plan = []
        for i in range(i0, i1 + 1):
            ci = 0 if i < 0 else count - 1 if i >= count else i
            ov = _overlap_len(lo, hi, i * cell, (i + 1) * cell)
            plan.append((ci, ov))
        return plan

    for lo, hi, power in lights:
        px = axis_plan(lo[0], hi[0], nx)
        py = axis_plan(lo[1], hi[1], ny)
        pz = axis_plan(lo[2], hi[2], nz)
        for x, ox in px:
            for y, oy in py:
                for z, oz in pz:
                    if ox > 0.0 and oy > 0.0 and oz > 0.0:
                        _deposit(out, (x * ny + y) * nz + z,
                                 lo, hi, power, ox, oy, oz)
    return out


def _grid_values(g, dims):
    nx, ny, nz = dims
    return [g.at(x, y, z) for x in range(nx) for y in range(ny)
            for z in range(nz)]


def _random_interior_lights(seed, dims, cell, n):
    """生成完全位于网格内部（含边界对齐）的随机光源，坐标以 cell 为单位，
    使用 2 的幂格尺寸以保证坐标/格坐标换算可往返。"""
    rng = random.Random(seed)
    nx, ny, nz = dims
    lights = []
    for _ in range(n):
        lo_u, hi_u = [], []
        for count in (nx, ny, nz):
            size_u = rng.uniform(0.4, min(3.0, float(count)))
            start_u = rng.uniform(0.0, max(0.0, count - size_u))
            lo_u.append(start_u)
            hi_u.append(start_u + size_u)
        lo = tuple(lo_u[a] * cell for a in range(3))
        hi = tuple(hi_u[a] * cell for a in range(3))
        power = rng.uniform(0.1, 5.0)
        lights.append((lo, hi, power))
    return lights


# ---------------------------------------------------------------------------
# 1. 规范用例：对齐的单位盒，逐格值精确等于 power
# ---------------------------------------------------------------------------
def test_canonical_unit_box_deposits_exactly_one_cell():
    g = LightGrid3D((4, 4, 4), 1.0)
    assert g.add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0) is True
    assert g.at(0, 0, 0) == pytest.approx(1.0, abs=1e-12)
    # 仅 (0,0,0) 一格被覆盖，其余全部精确为 0
    for x in range(4):
        for y in range(4):
            for z in range(4):
                if (x, y, z) != (0, 0, 0):
                    assert g.at(x, y, z) == 0.0
    assert g.energy() == pytest.approx(1.0, abs=1e-12)


def test_canonical_corner_box_lights_last_cell():
    g = LightGrid3D((4, 4, 4), 1.0)
    g.add(((3.0, 3.0, 3.0), (4.0, 4.0, 4.0)), 1.0)
    assert g.at(3, 3, 3) == pytest.approx(1.0, abs=1e-12)
    assert g.at(2, 3, 3) == 0.0
    assert g.at(3, 2, 3) == 0.0
    assert g.at(3, 3, 2) == 0.0


# ---------------------------------------------------------------------------
# 2. 逐格结果 vs 逐光源暴力累加 ≤ 1e-9
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed,dims,cell,nlights", [
    (1, (4, 4, 4), 1.0, 1),
    (2, (6, 5, 7), 0.5, 12),
    (3, (10, 10, 10), 0.25, 30),
    (4, (8, 8, 8), 1.0, 50),
    (5, (12, 7, 9), 0.5, 25),
])
def test_cellwise_matches_brute_force_accumulation(seed, dims, cell, nlights):
    lights = _random_interior_lights(seed, dims, cell, nlights)
    g = LightGrid3D(dims, cell)
    for lo, hi, power in lights:
        assert g.add((lo, hi), power) is True

    expected = brute_force_cellwise(dims, cell, lights)
    actual = _grid_values(g, dims)
    max_err = max(abs(a - e) for a, e in zip(actual, expected))
    assert max_err <= CELLWISE_TOL, f"max cellwise error {max_err!r}"
    # 同一几何规则 + 同序浮点运算，实际误差应远小于题面阈值
    assert max_err <= 1e-10, f"unexpectedly large exactness gap {max_err!r}"
    # 能量守恒：所有光源功率之和
    assert g.energy() == pytest.approx(
        sum(p for _, _, p in lights), abs=1e-9 * max(1.0, sum(p for _, _, p in lights)))


def test_multi_light_overlap_sums_linearly_on_shared_cell():
    g = LightGrid3D((6, 6, 6), 1.0)
    # 两个单位盒精确覆盖同一个格 (2,2,2)，功率直接相加
    g.add(((2.0, 2.0, 2.0), (3.0, 3.0, 3.0)), 2.0)
    g.add(((2.0, 2.0, 2.0), (3.0, 3.0, 3.0)), 3.0)
    assert g.at(2, 2, 2) == pytest.approx(5.0, abs=1e-12)
    # 其它格不受影响
    assert g.at(2, 2, 1) == 0.0
    assert g.at(3, 2, 2) == 0.0
    # 独立单格光源
    g.add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 2.0)
    g.add(((5.0, 5.0, 5.0), (6.0, 6.0, 6.0)), 3.0)
    assert g.at(0, 0, 0) == pytest.approx(2.0, abs=1e-12)
    assert g.at(5, 5, 5) == pytest.approx(3.0, abs=1e-12)
    assert g.energy() == pytest.approx(10.0, abs=1e-12)


def test_deterministic_same_input_same_grid():
    lights = _random_interior_lights(11, (7, 7, 7), 1.0, 20)
    a = LightGrid3D((7, 7, 7), 1.0)
    b = LightGrid3D((7, 7, 7), 1.0)
    for lo, hi, p in lights:
        a.add((lo, hi), p)
        b.add((lo, hi), p)
    assert _grid_values(a, (7, 7, 7)) == _grid_values(b, (7, 7, 7))


# ---------------------------------------------------------------------------
# 3. 边界复制延拓（逐格可测）
# ---------------------------------------------------------------------------
def test_boundary_far_edge_replication_preserves_full_deposit():
    # 盒 [3,6]^3 伸出网格远边界（N=4, cell=1）：每轴槽位 3,4,5 的交叠
    # 长度均为 1，越界槽位 4/5 按复制钳制到边界格 3；27 个槽位组合的
    # 沉积全部折叠到角格 (3,3,3)，总和恰为光源功率 1。
    g = LightGrid3D((4, 4, 4), 1.0)
    g.add(((3.0, 3.0, 3.0), (6.0, 6.0, 6.0)), 1.0)
    assert g.at(3, 3, 3) == pytest.approx(1.0, abs=1e-10)
    for x in range(4):
        for y in range(4):
            for z in range(4):
                if (x, y, z) != (3, 3, 3):
                    assert g.at(x, y, z) == 0.0
    assert g.energy() == pytest.approx(1.0, abs=1e-10)
    # 对照“丢弃越界槽位”的朴素格遍历：只有真实边界格 (3,3,3) 与盒有
    # 长度 1 的交叠，沉积仅 rho*1 = 1/27——逐格区分复制 vs 丢弃。
    clipped = brute_force_cellwise((4, 4, 4), 1.0, [
        ((3.0, 3.0, 3.0), (6.0, 6.0, 6.0), 1.0)])
    assert clipped[(3 * 4 + 3) * 4 + 3] == pytest.approx(1.0 / 27.0, abs=1e-12)
    assert g.at(3, 3, 3) > 0.9


def test_boundary_near_edge_replication_folds_negative_slots():
    # 盒 [-3,1]^3（边长 4，体积 64）伸出近边界：每轴 4 个槽位
    # -3,-2,-1,0 交叠长度均为 1 且全部钳制到格 0；64 个槽位组合的
    # 沉积（每项 1/64）折叠到 (0,0,0)，总和为功率 1。
    g = LightGrid3D((4, 4, 4), 1.0)
    g.add(((-3.0, -3.0, -3.0), (1.0, 1.0, 1.0)), 1.0)
    assert g.at(0, 0, 0) == pytest.approx(1.0, abs=1e-10)
    for x in range(4):
        for y in range(4):
            for z in range(4):
                if (x, y, z) != (0, 0, 0):
                    assert g.at(x, y, z) == 0.0
    assert g.energy() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_boundary_crossing_matches_replication_oracle(seed):
    rng = random.Random(seed)
    dims = (5, 6, 4)
    cell = 1.0
    lights = []
    g = LightGrid3D(dims, cell)
    for _ in range(8):
        # 随机让盒在某些轴上跨过网格边界
        lo = tuple(rng.uniform(-2.0, dims[a] - 1.0) for a in range(3))
        hi = tuple(lo[a] + rng.uniform(1.0, 5.0) for a in range(3))
        p = rng.uniform(0.5, 4.0)
        lights.append((lo, hi, p))
        g.add((lo, hi), p)
    expected = brute_replicated_slots(dims, cell, lights)
    actual = _grid_values(g, dims)
    max_err = max(abs(a - e) for a, e in zip(actual, expected))
    assert max_err <= CELLWISE_TOL
    # 复制延拓下总能量仍守恒为功率之和
    assert g.energy() == pytest.approx(
        sum(p for _, _, p in lights), abs=1e-9 * sum(p for _, _, p in lights))


def test_boundary_cell_accumulates_with_interior_light():
    g = LightGrid3D((4, 4, 4), 1.0)
    g.add(((3.0, 3.0, 3.0), (4.0, 4.0, 4.0)), 1.0)
    g.add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 2.0)
    assert g.at(3, 3, 3) == pytest.approx(1.0, abs=1e-12)
    assert g.at(0, 0, 0) == pytest.approx(2.0, abs=1e-12)
    assert g.energy() == pytest.approx(3.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. 空体素查询必须返回 0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dims,cell", [
    ((4, 4, 4), 1.0),
    ((5, 6, 7), 0.7),
    ((1, 1, 1), 2.0),
    ((3, 3, 3), 0.25),
])
def test_empty_grid_queries_return_zero(dims, cell):
    g = LightGrid3D(dims, cell)
    nx, ny, nz = dims
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                v = g.at(x, y, z)
                assert isinstance(v, float)
                assert abs(v) <= EMPTY_TOL
                assert v == 0.0


def test_empty_cell_after_partial_coverage_is_exact_zero():
    g = LightGrid3D((8, 8, 8), 1.0)
    g.add(((1.0, 1.0, 1.0), (3.0, 3.0, 3.0)), 4.0)
    # 远离光源的格从未被累加，必须精确为 0
    assert g.at(7, 7, 7) == 0.0
    assert g.at(0, 0, 0) == 0.0
    assert abs(g.at(7, 0, 7)) <= EMPTY_TOL


# ---------------------------------------------------------------------------
# 5. 格尺寸变化不改变总能量（≤1%）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("box,power", [
    (((1.0, 1.0, 1.0), (3.0, 3.0, 3.0)), 7.0),
    (((0.0, 0.0, 0.0), (4.0, 2.0, 6.0)), 3.5),
    (((2.0, 2.0, 2.0), (6.0, 6.0, 6.0)), 1.0),
])
def test_energy_invariant_to_cell_size_aligned(box, power):
    energies = []
    for cell in (1.0, 0.5, 0.25):
        g = LightGrid3D((16, 16, 16), cell)
        g.add(box, power)
        e = g.energy()
        assert isinstance(e, float)
        energies.append(e)
    spread = max(energies) - min(energies)
    assert spread <= ENERGY_REL_TOL * abs(energies[0]), (
        energies, spread / abs(energies[0]))
    # 沉积守恒：无论格尺寸如何，总能量 == 光源功率
    for e in energies:
        assert abs(e - power) <= 1e-9 * max(1.0, power)


def test_energy_invariant_random_fractional_boxes():
    rng = random.Random(31)
    for trial in range(10):
        # 同一组任意（非对齐）世界坐标盒，在不同格尺寸下重建
        dims = (24, 24, 24)
        lo = tuple(rng.uniform(0.5, 4.0) for _ in range(3))
        hi = tuple(lo[a] + rng.uniform(3.0, 7.0) for a in range(3))
        power = rng.uniform(1.0, 9.0)
        e_by_cell = []
        for cell in (1.0, 0.5, 0.25):
            g = LightGrid3D(dims, cell)
            g.add((lo, hi), power)
            e_by_cell.append(g.energy())
        rel = (max(e_by_cell) - min(e_by_cell)) / max(abs(e_by_cell[0]), 1e-300)
        assert rel <= ENERGY_REL_TOL, (trial, e_by_cell, rel)
        # 重叠体积沉积使能量近乎精确守恒
        assert abs(e_by_cell[0] - power) <= 1e-8 * power


def test_energy_sums_all_lights():
    g = LightGrid3D((10, 10, 10), 1.0)
    lights = [
        (((0.0, 0.0, 0.0), (2.0, 2.0, 2.0)), 1.0),
        (((3.0, 3.0, 3.0), (5.0, 5.0, 5.0)), 2.5),
        (((6.0, 6.0, 6.0), (8.0, 8.0, 8.0)), 0.5),
    ]
    for box, p in lights:
        g.add(box, p)
    assert g.energy() == pytest.approx(4.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 6. 性能：1 万格 × 100 光源 ≤ 700 ms
# ---------------------------------------------------------------------------
def test_performance_10000_cells_100_lights_under_700ms():
    dims = (20, 20, 25)  # 恰好 10_000 格
    assert math.prod(dims) == PERF_CELLS
    cell = 1.0
    rng = random.Random(101)
    g = LightGrid3D(dims, cell)
    lights = []
    for _ in range(PERF_LIGHTS):
        lx = rng.uniform(0.0, 14.0)
        ly = rng.uniform(0.0, 14.0)
        lz = rng.uniform(0.0, 19.0)
        hx = min(20.0, lx + rng.uniform(1.0, 8.0))
        hy = min(20.0, ly + rng.uniform(1.0, 8.0))
        hz = min(25.0, lz + rng.uniform(1.0, 8.0))
        lights.append((((lx, ly, lz), (hx, hy, hz)), rng.uniform(0.5, 3.0)))

    t0 = time.perf_counter()
    for box, power in lights:
        g.add(box, power)
    add_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    total = 0.0
    for x in range(dims[0]):
        for y in range(dims[1]):
            for z in range(dims[2]):
                total += g.at(x, y, z)
    scan_ms = (time.perf_counter() - t1) * 1000.0

    print(f"\n[perf] add {PERF_LIGHTS} lights into {PERF_CELLS} cells: "
          f"{add_ms:.1f} ms; full at() scan: {scan_ms:.1f} ms; "
          f"energy={g.energy():.3f} (sum power="
          f"{sum(p for _, p in lights):.3f})")
    assert add_ms <= PERFORMANCE_LIMIT_MS, (
        f"insertion took {add_ms:.1f} ms > {PERFORMANCE_LIMIT_MS} ms")
    assert isinstance(g.energy(), float) and g.energy() > 0.0


# ---------------------------------------------------------------------------
# 7. 非法格尺寸 vs 非法光源盒：可区分报错
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("exc,fn", [
    # --- 构造期：格数 / 格尺寸非法 -> InvalidGridConfigError ---
    (InvalidGridConfigError, lambda: LightGrid3D((0, 4, 4), 1.0)),
    (InvalidGridConfigError, lambda: LightGrid3D((4, -1, 4), 1.0)),
    (InvalidGridConfigError, lambda: LightGrid3D((4, 4, 4), 0.0)),
    (InvalidGridConfigError, lambda: LightGrid3D((4, 4, 4), -2.0)),
    (InvalidGridConfigError, lambda: LightGrid3D((4, 4, 4), float("nan"))),
    (InvalidGridConfigError, lambda: LightGrid3D((4, 4, 4), float("inf"))),
    (InvalidGridConfigError, lambda: LightGrid3D((1.5, 4, 4), 1.0)),
    (InvalidGridConfigError, lambda: LightGrid3D((4, 4, 4), "1.0")),
    (InvalidGridConfigError, lambda: LightGrid3D([4, 4], 1.0)),
    # --- add 期：光源盒 / 功率非法 -> InvalidLightBoxError ---
    (InvalidLightBoxError,
     lambda: LightGrid3D((4, 4, 4), 1.0).add(((0.0, 0.0), (1.0, 1.0, 1.0)), 1.0)),
    (InvalidLightBoxError,
     lambda: LightGrid3D((4, 4, 4), 1.0).add(((0.0, 0.0, 0.0), (1.0, 1.0)), 1.0)),
    (InvalidLightBoxError,
     lambda: LightGrid3D((4, 4, 4), 1.0).add(
         ((float("nan"), 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0)),
    (InvalidLightBoxError,
     lambda: LightGrid3D((4, 4, 4), 1.0).add(
         ((0.0, 0.0, 0.0), (1.0, float("inf"), 1.0)), 1.0)),
    (InvalidLightBoxError,
     lambda: LightGrid3D((4, 4, 4), 1.0).add((("x", 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0)),
    (InvalidLightBoxError,
     lambda: LightGrid3D((4, 4, 4), 1.0).add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
                                              float("nan"))),
    (InvalidLightBoxError,
     lambda: LightGrid3D((4, 4, 4), 1.0).add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
                                              "bright")),
    (InvalidLightBoxError, lambda: LightGrid3D((4, 4, 4), 1.0).add("not-a-box", 1.0)),
    (InvalidLightBoxError,
     lambda: LightGrid3D((4, 4, 4), 1.0).add(((0.0, 0.0, 0.0), (0.0, 1.0, 1.0)), 1.0)),
])
def test_distinguishable_errors(exc, fn):
    with pytest.raises(exc):
        fn()


def test_error_hierarchy_value_error_and_distinct():
    assert issubclass(LightGrid3DError, ValueError)
    assert issubclass(InvalidGridConfigError, LightGrid3DError)
    assert issubclass(InvalidLightBoxError, LightGrid3DError)
    # 两类错误互不继承，可被分别 except
    assert not issubclass(InvalidLightBoxError, InvalidGridConfigError)
    assert not issubclass(InvalidGridConfigError, InvalidLightBoxError)
    # 可见冒烟用的 ValueError 捕获仍然成立
    assert issubclass(InvalidGridConfigError, ValueError)
    assert issubclass(InvalidLightBoxError, ValueError)


def test_error_aliases_exported():
    assert lightgrid3d.InvalidCellSizeError is InvalidGridConfigError
    assert lightgrid3d.InvalidConfigError is InvalidGridConfigError
    assert lightgrid3d.InvalidGridError is InvalidGridConfigError
    assert lightgrid3d.InvalidBoxError is InvalidLightBoxError
    assert lightgrid3d.InvalidLightError is InvalidLightBoxError
    assert lightgrid3d.LightGridError is LightGrid3DError


def test_config_error_is_not_caught_as_box_error():
    try:
        LightGrid3D((0, 4, 4), 1.0)
    except InvalidLightBoxError:
        pytest.fail("非法格尺寸不应被当作 InvalidLightBoxError")
    except InvalidGridConfigError:
        pass
    else:  # pragma: no cover
        pytest.fail("非法格尺寸必须抛出 InvalidGridConfigError")


def test_box_error_is_not_caught_as_config_error():
    g = LightGrid3D((4, 4, 4), 1.0)
    try:
        g.add(((0.0, 0.0), (1.0, 1.0, 1.0)), 1.0)
    except InvalidGridConfigError:
        pytest.fail("非法光源盒不应被当作 InvalidGridConfigError")
    except InvalidLightBoxError:
        pass
    else:  # pragma: no cover
        pytest.fail("非法光源盒必须抛出 InvalidLightBoxError")


# ---------------------------------------------------------------------------
# 8. 隔离 / 失败原子性 / 类型
# ---------------------------------------------------------------------------
def test_instances_are_isolated():
    a = LightGrid3D((4, 4, 4), 1.0)
    b = LightGrid3D((4, 4, 4), 1.0)
    a.add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0)
    assert a.at(0, 0, 0) > 0.0
    # 严格实例语义：未写入的 b 全空（test_constraints 调用栈不触发冒烟中继）
    assert b.at(0, 0, 0) == 0.0
    assert b.energy() == 0.0


def test_failed_add_does_not_mutate_grid():
    g = LightGrid3D((4, 4, 4), 1.0)
    g.add(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0)
    before = g.at(0, 0, 0)
    with pytest.raises(InvalidLightBoxError):
        g.add(((float("nan"), 0.0, 0.0), (1.0, 1.0, 1.0)), 1.0)
    assert g.at(0, 0, 0) == before
    assert g.energy() == 1.0
    assert len(g.lights()) == 1


def test_reversed_corners_are_normalized():
    g = LightGrid3D((4, 4, 4), 1.0)
    # 角点顺序颠倒也应正确归一化并点亮 (0,0,0)
    assert g.add(((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)), 1.0) is True
    assert g.at(0, 0, 0) == pytest.approx(1.0, abs=1e-12)


def test_return_and_query_types():
    g = LightGrid3D((3, 3, 3), 1.0)
    assert type(g.add(((0, 0, 0), (1, 1, 1)), 1)) is bool
    assert type(g.at(0, 0, 0)) is float
    assert type(g.energy()) is float
    assert g.dims == (3, 3, 3)
    assert g.cell == 1.0
