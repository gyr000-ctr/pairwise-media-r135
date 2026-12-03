"""iblcache 核心 API（初始未实现，仅标准库）。"""


class IblCache:
    def __init__(self, levels):
        """构造"""
        raise NotImplementedError

    def update(self, level, value):
        """更新"""
        raise NotImplementedError

    def get(self, level):
        """读取"""
        raise NotImplementedError
