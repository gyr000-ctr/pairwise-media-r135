"""brdfpreint 核心 API（初始未实现，仅标准库）。"""


class BrdfPreint:
    def __init__(self, size, samples):
        """构造"""
        raise NotImplementedError

    def lookup(self, rough, n_dot_v):
        """查表"""
        raise NotImplementedError

    def integrate(self, rough, n_dot_v):
        """暴力积分"""
        raise NotImplementedError
