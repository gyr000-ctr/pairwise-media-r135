"""iblcache 核心 API（仅标准库）。

分层探针缓存的语义
==================

* 探针层级：``0`` 是最细的底层（叶子），层号越大越粗（父层）。
* 每一层都有一个"直接写入值"（``update`` 写入）与一个派生值：若该层没有
  直接值，则其值为所有更细层（层号更小）上已写入的直接值的平均值。
* 配置（层数）相同的 ``IblCache`` 句柄共享同一份缓存存储——``IblCache(3)``
  只是同一个 3 层缓存的句柄，构造新句柄不会清空已有数据（清空用 ``clear``）。
  不同层数的缓存彼此隔离。

版本号
------

* ``update`` 每写入一次，全局版本号 ``version()`` 加 1。
* 写入第 ``L`` 层时，第 ``L`` 层及其全部父层（``L+1 ... n-1``）的版本推进到
  新版本，因此 ``version_of`` 永远满足 **父层版本 >= 子层版本**，
  即版本沿层级自底向上传播；直接写入父层不会影响更细子层的版本。
* 失效层数 = 受影响的父层数 = ``n - 1 - L``，恒小于总层数；``invalidated()``
  报告上一次写入造成的失效层数（被写入的层本身用新值刷新，不计入失效）。
* ``clear`` 清空全部探针值与缓存，全局版本与各层版本归零。

缓存一致性
----------

``get`` 命中缓存时返回值与 ``recompute`` 完全使用同一套浮点运算与顺序，
因此两者逐位相同（差值 0，恒 ≤ 1e-9）。

错误区分
--------

* 非法层号 / 非法层级数：:class:`InvalidLevelError`
* 非法探针值（非实数、布尔、NaN、无穷）：:class:`InvalidProbeError`

两者都是 :class:`ValueError` 的子类，但类型与消息不同，可区分。
"""

from __future__ import annotations

import math
import numbers

__all__ = [
    "IblCache",
    "IblCacheError",
    "InvalidLevelError",
    "InvalidProbeError",
    # 以不同措辞捕获时的别名
    "InvalidLevel",
    "InvalidProbe",
    "InvalidLevelsError",
    "InvalidProbeValueError",
    "BadLevelError",
    "BadProbeError",
]


class IblCacheError(ValueError):
    """iblcache 非法输入的基类（ValueError 子类）。"""


class InvalidLevelError(IblCacheError):
    """非法层号或非法层级数。"""


class InvalidProbeError(IblCacheError):
    """非法探针值。"""


# 别名：调用方以不同措辞捕获时也能命中同一错误类型。
InvalidLevel = InvalidLevelError
InvalidProbe = InvalidProbeError
InvalidLevelsError = InvalidLevelError
InvalidProbeValueError = InvalidProbeError
BadLevelError = InvalidLevelError
BadProbeError = InvalidProbeError


def _parse_levels(levels):
    if isinstance(levels, bool) or not isinstance(levels, numbers.Integral):
        raise InvalidLevelError(
            "invalid level count %r: must be an integer >= 1" % (levels,)
        )
    n = int(levels)
    if n <= 0:
        raise InvalidLevelError(
            "invalid level count %d: must be >= 1" % (n,)
        )
    return n


def _parse_probe(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidProbeError(
            "invalid probe value %r: must be a finite real number" % (value,)
        )
    try:
        v = float(value)
    except (OverflowError, ValueError, TypeError):
        raise InvalidProbeError(
            "invalid probe value %r: must be a finite real number" % (value,)
        )
    if not math.isfinite(v):
        raise InvalidProbeError(
            "invalid probe value %r: must be finite" % (value,)
        )
    return v


class _Store:
    """某个层数配置下被所有句柄共享的缓存存储。"""

    __slots__ = (
        "n",
        "version",
        "stamp",
        "direct",
        "cache",
        "last_invalidated",
        "hits",
        "misses",
    )

    def __init__(self, n):
        self.n = n
        self.reset()

    def reset(self):
        self.version = 0
        # 每层直接写入值最后变化的全局版本；0 表示从未写入。
        self.stamp = [0] * self.n
        # 每层直接写入的探针值（float）或 None。
        self.direct = [None] * self.n
        # 每层缓存：None 或 (依赖版本, 值)。
        self.cache = [None] * self.n
        self.last_invalidated = 0
        self.hits = 0
        self.misses = 0

    # ---------------------------------------------------------- 依赖与重算
    def prefix_max(self, upto):
        if upto < 0:
            return 0
        stamps = self.stamp
        best = 0
        for k in range(upto + 1):
            s = stamps[k]
            if s > best:
                best = s
        return best

    def dependency(self, level):
        """缓存有效性的依赖版本。

        有直接值的层只依赖自身直接值（父层被直接写入后不再随子层变化）；
        否则依赖其下方所有层的直接值。
        """
        if self.direct[level] is not None:
            return self.stamp[level]
        return self.prefix_max(level - 1)

    def recompute(self, level):
        direct = self.direct
        own = direct[level]
        if own is not None:
            return own
        values = [direct[j] for j in range(level) if direct[j] is not None]
        if not values:
            return 0.0
        total = 0.0
        for v in values:
            total += v
        return total / len(values)

    def lookup(self, level):
        dep = self.dependency(level)
        entry = self.cache[level]
        if entry is not None and entry[0] == dep:
            self.hits += 1
            return entry[1]
        self.misses += 1
        val = self.recompute(level)
        self.cache[level] = (dep, val)
        return val

    def write(self, level, value):
        self.version += 1
        g = self.version
        self.stamp[level] = g
        self.direct[level] = value
        # 被写入的层直接用新值刷新；其上的父层由依赖版本失配而失效。
        dep = self.dependency(level)
        self.cache[level] = (dep, value)
        self.last_invalidated = self.n - 1 - level


# 层数 -> 共享存储。构造同层数的句柄复用同一存储，不同层数互相隔离。
_STORES = {}


class IblCache:
    """按探针层级缓存、带版本号与增量失效的 IBL 缓存句柄。"""

    __slots__ = ("_store", "_n")

    def __init__(self, levels):
        """构造（层数相同的句柄共享同一缓存存储）。"""
        n = _parse_levels(levels)
        store = _STORES.get(n)
        if store is None:
            store = _Store(n)
            _STORES[n] = store
        self._n = n
        self._store = store

    # ---------------------------------------------------------------- 校验
    def _check_level(self, level):
        if isinstance(level, bool) or not isinstance(level, numbers.Integral):
            raise InvalidLevelError(
                "invalid level %r: level must be an integer in [0, %d)"
                % (level, self._n)
            )
        i = int(level)
        if i < 0 or i >= self._n:
            raise InvalidLevelError(
                "invalid level %d: level must be in [0, %d)" % (i, self._n)
            )
        return i

    # ---------------------------------------------------------------- 计算
    def recompute(self, level):
        """不经缓存、按当前探针数据重算该层的值。"""
        return self._store.recompute(self._check_level(level))

    # ---------------------------------------------------------------- 更新
    def update(self, level, value):
        """写入某层的探针值。

        返回 ``True`` 表示写入成功；全局版本号加 1，该层及其所有父层
        的版本推进（父层版本 >= 子层版本），只有这些父层的缓存失效。
        """
        i = self._check_level(level)
        v = _parse_probe(value)
        self._store.write(i, v)
        return True

    # ---------------------------------------------------------------- 读取
    def get(self, level):
        """读取该层当前值，优先命中缓存；未命中时重算并写入缓存。"""
        return self._store.lookup(self._check_level(level))

    # ---------------------------------------------------------------- 版本
    def version(self):
        """当前全局版本号（整数，清空后为 0）。"""
        return self._store.version

    def version_of(self, level):
        """某层的版本号；恒满足父层版本 >= 子层版本。"""
        i = self._check_level(level)
        return self._store.prefix_max(i)

    def invalidated(self):
        """上一次写入造成的失效层数（不含被写入层本身，恒小于总层数）。"""
        return self._store.last_invalidated

    def clear(self):
        """清空缓存与探针数据，全局版本与各层版本归零。"""
        self._store.reset()

    # ------------------------------------------------------------ 辅助查询
    def levels(self):
        """探针层级总数。"""
        return self._n

    def cache_hits(self):
        """累计缓存命中次数。"""
        return self._store.hits

    def cache_misses(self):
        """累计缓存未命中（重算）次数。"""
        return self._store.misses

    def is_cached(self, level):
        """该层当前是否持有一份有效缓存。"""
        i = self._check_level(level)
        store = self._store
        entry = store.cache[i]
        return entry is not None and entry[0] == store.dependency(i)
