"""imglocaltone 核心 API（初始未实现，仅标准库）。"""


class LocalTone:
    def __init__(self, radius, strength):
        """构造"""
        raise NotImplementedError

    def base(self, image):
        """基底"""
        raise NotImplementedError

    def apply(self, image):
        """映射"""
        raise NotImplementedError
