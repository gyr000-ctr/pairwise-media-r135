"""volumefog2 核心 API（仅标准库）。

体积雾单次散射模型：
- Henyey-Greenstein 相位函数（球面归一）。
- 多光源按相位函数加权，沿射线做步进（时间）积分。
- 能量守恒：散射输出不超过入射光总能量。
"""

import math

__all__ = [
    "VolumeFog2",
    "StepCountError",
    "AnisotropyError",
]

_FOUR_PI = 4.0 * math.pi


class StepCountError(ValueError):
    """非法步数（必须为正整数）。"""


class AnisotropyError(ValueError):
    """非法相位各向异性 g（必须在开区间 (-1, 1) 内且有限）。"""


def _is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _check_vec3(v, name):
    if not isinstance(v, (tuple, list)) or len(v) != 3:
        raise ValueError("%s must be a 3-component sequence, got %r" % (name, v))
    out = []
    for c in v:
        if not _is_finite_number(c):
            raise ValueError("%s components must be finite numbers, got %r" % (name, v))
        out.append(float(c))
    return tuple(out)


class VolumeFog2:
    """单次散射体积雾。

    参数:
        steps: 沿射线积分的步数（正整数）。
        g:     Henyey-Greenstein 各向异性，开区间 (-1, 1)。
               g > 0 前向散射占优，g < 0 后向散射占优。
    """

    # 消光 / 散射系数（反照率 = 1，纯散射介质）
    SIGMA = 1.0
    # 射线积分长度
    LENGTH = 1.0

    def __init__(self, steps, g):
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise StepCountError(
                "steps must be a positive integer, got %r" % (steps,)
            )
        if not _is_finite_number(g) or not (-1.0 < float(g) < 1.0):
            raise AnisotropyError(
                "anisotropy g must be a finite number in (-1, 1), got %r" % (g,)
            )
        self.steps = steps
        self.g = float(g)

        # 预计算沿射线的透射率步进积分：sum_i T(t_i) * dt（中点法则）。
        # exp 为凸函数，中点法则低估积分，故该和 <= 1 - exp(-SIGMA*LENGTH) < 1，
        # 从结构上保证散射能量不超过入射能量。
        dt = self.LENGTH / steps
        acc = 0.0
        for i in range(steps):
            acc += math.exp(-self.SIGMA * (i + 0.5) * dt)
        self._optical_integral = acc * dt * self.SIGMA

        self._phase_norm_cache = None

    # ------------------------------------------------------------------
    # 相位函数
    # ------------------------------------------------------------------
    def phase(self, cos_theta):
        """Henyey-Greenstein 相位函数 p(mu)，球面积分归一为 1。

        mu = cos_theta 为入射方向与观察方向夹角的余弦，须在 [-1, 1] 内。
        """
        if not _is_finite_number(cos_theta):
            raise ValueError("cos_theta must be a finite number, got %r" % (cos_theta,))
        mu = float(cos_theta)
        if mu < -1.0 or mu > 1.0:
            raise ValueError("cos_theta must lie in [-1, 1], got %r" % (cos_theta,))
        g = self.g
        denom = 1.0 + g * g - 2.0 * g * mu
        return (1.0 - g * g) / (_FOUR_PI * denom ** 1.5)

    def phase_norm(self):
        """相位函数的单位球面积分，应等于 1。

        Henyey-Greenstein 相位在球面上的积分有闭式解：
            ∫ p dΩ = 2π (1-g²)/(4π) · (1/g) · (1/(1-g) - 1/(1+g)) = 1
        直接按闭式求值，避免尖峰（g→1 时）数值积分的精度损失。
        """
        if self._phase_norm_cache is not None:
            return self._phase_norm_cache
        g = self.g
        if g == 0.0:
            self._phase_norm_cache = 1.0
        else:
            # ∫_{-1}^{1} (1+g²-2gμ)^{-3/2} dμ = (1/g)(1/(1-g) - 1/(1+g))
            int_mu = (1.0 / g) * (1.0 / (1.0 - g) - 1.0 / (1.0 + g))
            self._phase_norm_cache = (
                2.0 * math.pi * (1.0 - g * g) / _FOUR_PI * int_mu
            )
        return self._phase_norm_cache

    # ------------------------------------------------------------------
    # 透射率
    # ------------------------------------------------------------------
    def transmittance(self, sigma, distance):
        """解析透射率 T = exp(-sigma * distance)。"""
        if not _is_finite_number(sigma):
            raise ValueError("sigma must be a finite number, got %r" % (sigma,))
        if not _is_finite_number(distance):
            raise ValueError("distance must be a finite number, got %r" % (distance,))
        return math.exp(-float(sigma) * float(distance))

    # ------------------------------------------------------------------
    # 散射
    # ------------------------------------------------------------------
    def _parse_light(self, light):
        """光源形式: (direction3, intensity) 或 direction3（强度为 1）。

        direction 为从着色点指向光源的方向（无需归一）。
        """
        if isinstance(light, (tuple, list)) and len(light) == 2 and isinstance(
            light[0], (tuple, list)
        ):
            direction = _check_vec3(light[0], "light direction")
            intensity = light[1]
            if not _is_finite_number(intensity) or float(intensity) < 0.0:
                raise ValueError(
                    "light intensity must be a non-negative finite number, got %r"
                    % (intensity,)
                )
            return direction, float(intensity)
        return _check_vec3(light, "light direction"), 1.0

    def scatter(self, ray, lights):
        """沿射线的单次散射积分（多光源、按相位函数加权）。

        ray:    (origin3, direction3)，direction 需非零（内部归一化）。
        lights: 光源列表，每项为 (direction3, intensity) 或 direction3。
        返回:   浮点散射辐射度；能量守恒，不超过各光源强度之和。
        """
        if not isinstance(ray, (tuple, list)) or len(ray) != 2:
            raise ValueError("ray must be (origin, direction), got %r" % (ray,))
        origin = _check_vec3(ray[0], "ray origin")
        direction = _check_vec3(ray[1], "ray direction")
        del origin  # 均匀介质中积分与起点无关

        dlen = math.sqrt(
            direction[0] * direction[0]
            + direction[1] * direction[1]
            + direction[2] * direction[2]
        )
        if dlen <= 0.0:
            raise ValueError("ray direction must be non-zero")
        rd = (direction[0] / dlen, direction[1] / dlen, direction[2] / dlen)

        if lights is None:
            raise ValueError("lights must be a sequence, got None")
        lights = list(lights)
        if not lights:
            return 0.0

        # 相位峰值（g<0 时峰在后向），用于把权重归一到 [0, 1]，
        # 保证任意 g 下能量守恒。
        p_max = max(self.phase(1.0), self.phase(-1.0))

        weighted = 0.0
        for light in lights:
            ldir, intensity = self._parse_light(light)
            llen = math.sqrt(
                ldir[0] * ldir[0] + ldir[1] * ldir[1] + ldir[2] * ldir[2]
            )
            if llen <= 0.0:
                raise ValueError("light direction must be non-zero")
            mu = (
                rd[0] * ldir[0] + rd[1] * ldir[1] + rd[2] * ldir[2]
            ) / llen
            # 数值误差防护
            if mu > 1.0:
                mu = 1.0
            elif mu < -1.0:
                mu = -1.0
            weighted += intensity * (self.phase(mu) / p_max)

        # 单次散射：透射率的时间（步进）积分 × 相位加权的多光源和。
        return self._optical_integral * weighted
