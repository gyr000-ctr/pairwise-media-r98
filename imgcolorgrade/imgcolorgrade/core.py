"""imgcolorgrade 核心 API（初始未实现，仅标准库）。"""


class ColorGrade:
    def __init__(self, shadows, mids, highs, sat):
        """构造"""
        raise NotImplementedError

    def apply(self, rgb):
        """调色"""
        raise NotImplementedError

    def to_linear(self, x):
        """线性化"""
        raise NotImplementedError
