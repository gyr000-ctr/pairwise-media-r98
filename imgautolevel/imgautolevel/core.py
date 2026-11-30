"""imgautolevel 核心 API（初始未实现，仅标准库）。"""


class AutoLevel:
    def __init__(self, low, high):
        """构造"""
        raise NotImplementedError

    def bounds(self, image):
        """裁剪边界"""
        raise NotImplementedError

    def apply(self, image):
        """应用"""
        raise NotImplementedError
