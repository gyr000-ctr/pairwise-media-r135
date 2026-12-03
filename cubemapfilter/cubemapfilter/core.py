"""cubemapfilter 核心 API（初始未实现，仅标准库）。"""


class CubeFilter:
    def __init__(self, levels):
        """构造"""
        raise NotImplementedError

    def sample(self, dirn, rough):
        """采样"""
        raise NotImplementedError

    def weights(self, dirn):
        """面权重"""
        raise NotImplementedError
