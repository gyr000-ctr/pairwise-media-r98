"""imgwatermark 核心 API（初始未实现，仅标准库）。"""


class Watermark:
    def __init__(self, strength, seed):
        """构造"""
        raise NotImplementedError

    def embed(self, image, bits):
        """嵌入"""
        raise NotImplementedError

    def detect(self, image, n):
        """提取"""
        raise NotImplementedError
