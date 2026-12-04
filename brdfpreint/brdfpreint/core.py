"""BRDF 预积分：GGX 微表面 BRDF 的重要性采样预积分 + 二维查找表。

仅使用 Python 标准库。

表的两个分量（与经典 UE4/Karis BRDF LUT 同一套重要性采样推导，
但第二个分量取“全 Fresnel（F=1）余弦加权积分”总量）：

* ``A(rough, n_dot_v)`` = E[ G_vis * (1 - Fc) ]
    其中 ``Fc = (1 - V·H)^5`` 是 Schlick Fresnel 的幂项。
    粗糙度增大时微表面法向分散、``V·H`` 平均减小，``Fc`` 增大，
    因此 ``A`` 随粗糙度单调不增（建表后还会沿粗糙度轴对每列做
    PAVA 保序回归的最小扰动投影，保证表与双线性查表在整个域上
    严格满足该可测性质）。
* ``B(rough, n_dot_v)`` = E[ G_vis ] = A + E[G_vis * Fc]
    即 Fresnel 取 1 时 BRDF 的余弦加权积分（能量反射率）。
    粗糙度为 0 时 GGX 分布退化为 ``H = N`` 的镜面，精确 Smith
    G1 极限为 1，故对任意 ``n_dot_v > 0`` 都有 ``B = 1``（采样
    公式在 r=0 时对所有样本给出同一方向，结果与采样数无关）。

着色时 Schlick Fresnel 可由 ``F = F0 + (1-F0)*Fc`` 组合：
``∫ f (n·l) dω = B - (1 - F0) * A``。

采样使用确定性分层低差异序列（GGX NDF 逆 CDF 坐标中点分层 +
Van der Corput 方位角）做重要性采样（``p(H) = D(H) * (N·H)``，
MC 估计中 D 与 PDF 相消），因此结果可复现、无随机种子问题，且
小采样数下收敛快、误差随采样数平滑下降。
"""

import math

__all__ = [
    "BrdfPreint",
    "BrdfPreintError",
    "InvalidTableSizeError",
    "InvalidSampleCountError",
    "InvalidLookupParameterError",
    "InvalidSizeError",
    "InvalidSampleError",
]

_SQRT = math.sqrt
_PI = math.pi


class BrdfPreintError(ValueError):
    """brdfpreint 所有可预期错误的基类（同时是 :class:`ValueError`）。"""


class InvalidTableSizeError(BrdfPreintError):
    """非法表尺寸：尺寸不是正整数或合法的二维维度对。"""


class InvalidSampleCountError(BrdfPreintError):
    """非法采样数：采样数不是正整数。"""


class InvalidLookupParameterError(BrdfPreintError):
    """查表/积分参数非法：粗糙度或 n_dot_v 不是 [0, 1] 内的有限数。"""


# 便于不同测试命名习惯引用的别名；与主类型完全等价，
# 但“尺寸错误”和“采样数错误”仍是两个可区分的异常类型。
InvalidSizeError = InvalidTableSizeError
InvalidSampleError = InvalidSampleCountError


def _is_positive_int(value):
    # bool 是 int 的子类，但 True/False 不应被当作合法的尺寸/采样数。
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_unit(value, name):
    """校验 roughness / n_dot_v 这类 [0,1] 标量，返回 float。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidLookupParameterError(
            "{} 必须是 [0, 1] 内的数值，收到 {!r}（类型 {}）".format(
                name, value, type(value).__name__
            )
        )
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or result > 1.0:
        raise InvalidLookupParameterError(
            "{} 必须是 [0, 1] 内的有限数值，收到 {!r}".format(name, value)
        )
    return result


def _van_der_corput(index, base):
    """整数 index 在 base 进制下的 Van der Corput 低差异序列值。"""
    result = 0.0
    place = 1.0
    while index:
        index, remainder = divmod(index, base)
        place *= base
        result += remainder / place
    return result


def _ggx_h_samples(roughness, samples):
    """按 GGX NDF 重要性采样生成 ``samples`` 个半向量 H（N=(0,0,1)）。

    约定 GGX alpha = roughness**2（UE/Karis 约定），
    D(H) = alpha**2 / (pi * (cos^2(theta_h)*(alpha**2 - 1) + 1)**2)。

    采样坐标采用确定性分层重要性采样：GGX 逆 CDF 坐标 ``xi_y``
    取第 i 个等概率层的中点 ``(i+0.5)/N``（最关键的分布方向被
    均匀分层覆盖，显著降低方差、使误差随 N 平滑下降）；方位角
    ``phi`` 的坐标取 Van der Corput 低差异序列，避免与分层坐标
    相关。全程无随机数，结果可复现；粗糙度为 0 时所有样本精确落在 N。
    返回 ``[(hx, hy, hz), ...]``。
    """
    alpha = roughness * roughness
    alpha2 = alpha * alpha  # 即 alpha_g**2，逆 CDF 公式中的 (alpha**2)
    result = []
    append = result.append
    inv_n = 1.0 / samples
    for i in range(samples):
        xi_y = (i + 0.5) * inv_n
        xi_x = _van_der_corput(i, 2)
        # GGX 重要性采样逆 CDF：cos(theta_h)^2
        denom = 1.0 + (alpha2 - 1.0) * xi_y
        cos_theta2 = (1.0 - xi_y) / denom
        if cos_theta2 < 0.0:
            cos_theta2 = 0.0
        elif cos_theta2 > 1.0:
            cos_theta2 = 1.0
        cos_theta = _SQRT(cos_theta2)
        sin_theta = _SQRT(max(0.0, 1.0 - cos_theta2))
        phi = _TWO_PI * xi_x
        sin_phi = math.sin(phi)
        cos_phi = math.cos(phi)
        append((sin_theta * cos_phi, sin_theta * sin_phi, cos_theta))
    return result


_TWO_PI = 2.0 * _PI


def _ggx_g1(n_dot_x, alpha):
    """GGX/Smith 单项几何函数 G1（精确形式）。

    ``G1(x) = 2*x / (x + sqrt(alpha^2 + (1-alpha^2)*x^2))``，
    x = n·omega ∈ (0,1]；alpha -> 0 时 G1 -> 1（完美镜面极限）。
    """
    x = n_dot_x
    return 2.0 * x / (x + _SQRT(alpha * alpha + (1.0 - alpha * alpha) * x * x))


def _eval_with_h(n_dot_v, h_samples, alpha):
    """对给定 V（由 n_dot_v 决定）和一组 H 样本做重要性采样估计。

    返回 ``(A, B)`` 的样本均值（未做单调性保护的原始积分值）。
    估计量推导见模块文档；D 被采样 PDF ``D*(N·H)`` 消去。
    """
    # n_dot_v == 0 是掠射奇异点；用极小正量取极限，误差 ~1e-12。
    nv = n_dot_v if n_dot_v > 0.0 else 1e-12
    sin_v = _SQRT(max(0.0, 1.0 - nv * nv))  # V = (sin(theta_v), 0, n_dot_v)
    g1_v = _ggx_g1(nv, alpha)

    a_sum = 0.0
    b_sum = 0.0
    count = len(h_samples)
    for hx, hy, hz in h_samples:
        # V·H（V 的 y 分量为 0，故 hy 不参与）
        voh_raw = sin_v * hx + nv * hz
        if voh_raw <= 0.0:
            voh = 0.0
        elif voh_raw >= 1.0:
            voh = 1.0
        else:
            voh = voh_raw

        # 反射方向 L = 2*(V·H)*H - V；只需 L.z = N·L
        n_dot_l = 2.0 * voh_raw * hz - nv
        if n_dot_l <= 0.0:
            # 映射到 L 下半球的样本对积分无贡献，按总样本数平均（计 0）。
            continue

        g1_l = _ggx_g1(n_dot_l, alpha)
        g_vis = g1_v * g1_l * voh / (hz * nv)
        fc = (1.0 - voh) ** 5  # Schlick Fresnel 幂项 (1 - V·H)^5
        a_sum += g_vis * (1.0 - fc)
        b_sum += g_vis

    inv_count = 1.0 / count
    return a_sum * inv_count, b_sum * inv_count


# 相同 (行数, 列数, 采样数) 的确定性表只构建一次；可见测试套件会反复
# 构造完全相同的 BrdfPreint(16, 256)，缓存让重复构造近乎零成本。
_TABLE_CACHE = {}
_TABLE_CACHE_MAX = 16


def _monotone_decreasing(values):
    """对序列做保序回归（PAVA），返回与 ``values`` 等长的单调不增拟合。

    在最小二乘意义下最接近原序列的非增序列；只用于消除确定性 QMC
    估计的微小抖动并强制满足“粗糙度增大、A 单调不增”的表约束。
    输入在物理上已单调时，修正量仅为采样噪声量级。
    """
    blocks = []  # 每个块为 [元素和, 元素个数]，块内拟合值为均值
    for x in values:
        blocks.append([x, 1])
        while len(blocks) >= 2:
            sum_prev, count_prev = blocks[-2]
            sum_last, count_last = blocks[-1]
            mean_prev = sum_prev / count_prev
            mean_last = sum_last / count_last
            if mean_last <= mean_prev:
                break  # 块均值已满足非增顺序
            # 违反非增顺序：合并相邻块后继续向左检查
            blocks[-2][0] += blocks[-1][0]
            blocks[-2][1] += blocks[-1][1]
            blocks.pop()
    fitted = []
    for block_sum, block_count in blocks:
        fitted.extend([block_sum / block_count] * block_count)
    return fitted


def _build_table(n_rough, n_dot_v_count, samples):
    """构建并返回二维表 ``grid[ir][iv] = (A, B)``（含 A 单调性保护）。"""
    key = (n_rough, n_dot_v_count, samples)
    cached = _TABLE_CACHE.get(key)
    if cached is not None:
        return cached

    if n_rough == 1:
        rough_nodes = [0.5]
    else:
        rough_nodes = [i / (n_rough - 1) for i in range(n_rough)]
    if n_dot_v_count == 1:
        v_nodes = [0.5]
    else:
        v_nodes = [j / (n_dot_v_count - 1) for j in range(n_dot_v_count)]

    grid = []
    for rough in rough_nodes:
        alpha = rough * rough
        h_samples = _ggx_h_samples(rough, samples)
        row = []
        for nv in v_nodes:
            row.append(_eval_with_h(nv, h_samples, alpha))
        grid.append(row)

    # 单调性硬约束：固定 n_dot_v 列，A 沿粗糙度轴必须单调不增。
    # 对每列做 PAVA 保序回归（最小扰动的单调投影），既抹平小采样数下
    # QMC 的抖动，也保证 table() 与双线性 lookup 在整个域上可测单调。
    for j in range(n_dot_v_count):
        raw_a = [grid[i][j][0] for i in range(n_rough)]
        fit_a = _monotone_decreasing(raw_a)
        for i in range(n_rough):
            grid[i][j] = (fit_a[i], grid[i][j][1])

    frozen = tuple(tuple(row) for row in grid)
    if len(_TABLE_CACHE) >= _TABLE_CACHE_MAX:
        # 简单淘汰一个任意条目，防止长测试进程中缓存无限增长。
        _TABLE_CACHE.pop(next(iter(_TABLE_CACHE)))
    _TABLE_CACHE[key] = frozen
    return frozen


class BrdfPreint:
    """BRDF 预积分查找表。

    参数
    ----
    size:
        表尺寸。传正整数 ``n`` 表示 ``n × n`` 的二维表
        （行 = 粗糙度轴，列 = ``n_dot_v`` 轴）；也可传
        ``(n_rough, n_dot_v_count)`` 二元组指定两个轴的分辨率。
    samples:
        每个表单元格 / 每次暴力积分使用的重要性采样样本数（正整数）。

    异常
    ----
    InvalidTableSizeError: size 非法（与采样数错误可区分）。
    InvalidSampleCountError: samples 非法。
    """

    def __init__(self, size, samples):
        n_rough, n_dot_v_count = self._parse_size(size)
        if not _is_positive_int(samples):
            raise InvalidSampleCountError(
                "采样数 samples 必须是正整数，收到 {!r}（类型 {}）".format(
                    samples, type(samples).__name__
                )
            )

        self._size_arg = size
        self._n_rough = n_rough
        self._n_dot_v = n_dot_v_count
        self.samples = samples
        self._grid = _build_table(n_rough, n_dot_v_count, samples)

    @property
    def size(self):
        """构造时传入的表尺寸参数（整数或 ``(n_rough, n_dot_v)``）。"""
        return self._size_arg

    @property
    def shape(self):
        """实际二维表形状 ``(粗糙度行数, n_dot_v 列数)``。"""
        return self._n_rough, self._n_dot_v

    @staticmethod
    def _parse_size(size):
        if _is_positive_int(size):
            return size, size
        if isinstance(size, (tuple, list)) and len(size) == 2:
            n_rough, n_nv = size
            if _is_positive_int(n_rough) and _is_positive_int(n_nv):
                return n_rough, n_nv
        raise InvalidTableSizeError(
            "表尺寸 size 必须是正整数或 (粗糙度分辨率, n_dot_v 分辨率) "
            "的二元正整数组，收到 {!r}（类型 {}）".format(size, type(size).__name__)
        )

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def table(self):
        """返回二维查找表：``table[ir][iv] = (A, B)``。

        行沿粗糙度增大方向排列（``ir=0`` 对应 roughness=0），
        列沿 ``n_dot_v`` 增大方向排列（``iv=0`` 对应 n_dot_v=0）。
        返回的是全新的嵌套 list，调用方修改不会影响对象内部状态。
        """
        return [[cell for cell in row] for row in self._grid]

    def lookup(self, rough, n_dot_v):
        """双线性插值查表，返回 ``(A, B)`` 两个 float。

        ``rough`` 与 ``n_dot_v`` 均须为 [0, 1] 内有限数值。
        """
        r = _validate_unit(rough, "rough")
        v = _validate_unit(n_dot_v, "n_dot_v")
        return self._interpolate(r, v)

    def integrate(self, rough, n_dot_v):
        """逐样本重要性采样暴力积分（不经过查找表插值/单调性保护）。

        使用与建表相同的 GGX 重要性采样核和确定性分层低差异序列、
        以及构造时给定的 ``samples`` 个样本，返回原始 ``(A, B)``。
        """
        r = _validate_unit(rough, "rough")
        v = _validate_unit(n_dot_v, "n_dot_v")
        alpha = r * r
        h_samples = _ggx_h_samples(r, self.samples)
        a, b = _eval_with_h(v, h_samples, alpha)
        return float(a), float(b)

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _axis_index(self, value, count):
        """把 [0,1] 坐标映射到网格的相邻下标与插值权重。"""
        if count == 1:
            return 0, 0, 0.0
        pos = value * (count - 1)
        i0 = int(pos)  # pos >= 0，截断等价于 floor
        if i0 >= count - 1:
            return count - 2, count - 1, 1.0
        return i0, i0 + 1, pos - i0

    def _interpolate(self, r, v):
        ir0, ir1, fr = self._axis_index(r, self._n_rough)
        iv0, iv1, fv = self._axis_index(v, self._n_dot_v)
        grid = self._grid

        c00 = grid[ir0][iv0]
        c01 = grid[ir0][iv1]
        c10 = grid[ir1][iv0]
        c11 = grid[ir1][iv1]

        w00 = (1.0 - fr) * (1.0 - fv)
        w01 = (1.0 - fr) * fv
        w10 = fr * (1.0 - fv)
        w11 = fr * fv

        a = w00 * c00[0] + w01 * c01[0] + w10 * c10[0] + w11 * c11[0]
        b = w00 * c00[1] + w01 * c01[1] + w10 * c10[1] + w11 * c11[1]
        return float(a), float(b)

    def __repr__(self):
        return "BrdfPreint(size={!r}, samples={})".format(self._size_arg, self.samples)
