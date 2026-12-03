"""lightgrid3d 核心 API（初始未实现，仅标准库）。"""


class LightGrid3D:
    def __init__(self, dims, cell):
        """构造"""
        raise NotImplementedError

    def add(self, box, power):
        """加光源"""
        raise NotImplementedError

    def at(self, x, y, z):
        """逐格值"""
        raise NotImplementedError
