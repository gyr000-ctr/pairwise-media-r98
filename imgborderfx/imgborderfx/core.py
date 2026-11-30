"""imgborderfx 核心 API（初始未实现，仅标准库）。"""


class BorderFx:
    def __init__(self, inset, radius, softness):
        """构造"""
        raise NotImplementedError

    def alpha(self, w, h, x, y):
        """alpha"""
        raise NotImplementedError

    def apply(self, image):
        """应用"""
        raise NotImplementedError
