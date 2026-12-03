"""volumefog2 核心 API（初始未实现，仅标准库）。"""


class VolumeFog2:
    def __init__(self, steps, g):
        """构造"""
        raise NotImplementedError

    def phase(self, cos_theta):
        """相位函数"""
        raise NotImplementedError

    def scatter(self, ray, lights):
        """散射"""
        raise NotImplementedError
