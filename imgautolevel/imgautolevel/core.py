"""imgautolevel 核心 API（仅使用 Python 标准库）。

自动色阶 = 分位裁剪 + 通道独立的线性拉伸：

1. 分位数采用线性插值定义（R-7，与 numpy ``linear`` 分位约定一致）：
   对长度为 n 的升序样本，分位 q 位于下标 ``q*(n-1)``，跨两个相邻样本
   线性插值。该定义是解析的，不做就近取整，误差仅为浮点舍入量级。
2. 映射为单调不减的分段线性函数：
   ``x <= lo`` 钳位到 0.0，``x >= hi`` 钳位到 1.0，区间内为
   ``(x - lo) / (hi - lo)``。裁剪点分别精确映射到 0 / 1。
3. 动态范围塌缩（lo == hi，即常量通道/常量图）时无法做除法，
   按约定整体映射为中灰 0.5，输出仍为常量。
4. 多通道图像各通道独立统计、独立映射，通道下标与通道内像素
   的大小排序均保持不变。
"""


class AutoLevel:
    """分位裁剪自动色阶。

    Parameters
    ----------
    low, high: float
        裁剪分位，取值区间 [0, 1]，且 ``low <= high``。
        非法取值抛出 ``ValueError``，三类错误信息可区分：
        low 越界 / high 越界 / 顺序颠倒。
    """

    def __init__(self, low, high):
        if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
            raise TypeError("quantiles must be real numbers")
        if low != low or high != high:
            raise ValueError("quantiles must not be NaN")
        if not (0.0 <= low <= 1.0):
            raise ValueError(
                "low quantile out of range [0, 1]: {!r}".format(low)
            )
        if not (0.0 <= high <= 1.0):
            raise ValueError(
                "high quantile out of range [0, 1]: {!r}".format(high)
            )
        if low > high:
            raise ValueError(
                "low quantile must be <= high quantile: {!r} > {!r}".format(
                    low, high
                )
            )
        self.low = float(low)
        self.high = float(high)

    @staticmethod
    def _quantile(sorted_vals, q):
        """线性插值分位数（R-7），``sorted_vals`` 必须已升序排列。"""
        n = len(sorted_vals)
        pos = q * (n - 1)
        i = int(pos)
        if i + 1 >= n:
            return float(sorted_vals[-1])
        a = sorted_vals[i]
        b = sorted_vals[i + 1]
        if a == b:
            return float(a)
        # 含无穷大的区间无法做有限插值；按扩展实数语义取主导的无穷端点。
        if a == float("-inf"):
            return float(a)
        if b == float("inf"):
            return float(b)
        return float(a + (b - a) * (pos - i))

    @staticmethod
    def _collect(image):
        """展平二维图像并做合法性校验，返回值列表与原图行数。"""
        flat = []
        rows = 0
        append = flat.append
        for row in image:
            rows += 1
            for v in row:
                if not isinstance(v, (int, float)):
                    raise TypeError(
                        "pixel values must be int or float, got {!r}".format(
                            type(v).__name__
                        )
                    )
                if v != v:
                    raise ValueError("image contains NaN")
                append(v)
        if rows == 0 or not flat:
            raise ValueError("empty image")
        return flat, rows

    def _params(self, image):
        """返回 (排序后样本, 裁剪下界, 裁剪上界)。"""
        flat, _ = self._collect(image)
        flat.sort()
        lo = self._quantile(flat, self.low)
        hi = self._quantile(flat, self.high)
        return flat, lo, hi

    def bounds(self, image):
        """返回裁剪边界 ``(lo, hi)``（float 元组）。"""
        _, lo, hi = self._params(image)
        return (lo, hi)

    @staticmethod
    def _stretch(v, lo, hi, scale):
        """单点映射：钳位 + 线性拉伸，单调不减，端点精确到 0.0 / 1.0。

        ``scale`` 可能为 ``inf``（量化边界含正负无穷），此时不能直接做
        浮点除法（``inf + (-inf)`` 会产生 NaN），按钳位语义显式处理。
        """
        if v <= lo:
            return 0.0
        if v >= hi:
            return 1.0
        if scale == float("inf"):
            # 边界为无穷大时，有限的内部值无法到达对侧端点，统一给 0.0 / 1.0。
            return 0.0 if lo == float("-inf") else 1.0
        return (v - lo) / scale

    def apply(self, image):
        """对灰度/单通道二维图像应用自动色阶，返回同形状的 float 二维列表。"""
        _, lo, hi = self._params(image)
        if lo == hi:
            # 常量图：范围塌缩，约定映射为中灰且保持常量。
            return [[0.5 for _ in row] for row in image]
        scale = hi - lo
        stretch = self._stretch
        return [
            [stretch(v, lo, hi, scale) for v in row]
            for row in image
        ]

    def apply_channels(self, image):
        """对三维图像 ``image[row][col][channel]`` 做通道独立的自动色阶。

        各通道独立统计分位、独立映射，通道下标不变；通道内映射单调不减，
        因此通道内像素的大小排序保持不变。返回同形状的 float 列表。
        """
        height = len(image)
        if height == 0:
            raise ValueError("empty image")
        width = len(image[0])
        if width == 0:
            raise ValueError("empty image")
        channels = len(image[0][0])
        if channels == 0:
            raise ValueError("image has no channels")

        planes = [[] for _ in range(channels)]
        for row in image:
            if len(row) != width:
                raise ValueError(
                    "ragged image: expected {} pixels per row".format(width)
                )
            for pixel in row:
                if len(pixel) != channels:
                    raise ValueError(
                        "ragged image: expected {} channels per pixel".format(
                            channels
                        )
                    )
                for c in range(channels):
                    v = pixel[c]
                    if not isinstance(v, (int, float)):
                        raise TypeError(
                            "pixel values must be int or float, got {!r}".format(
                                type(v).__name__
                            )
                        )
                    if v != v:
                        raise ValueError("image contains NaN")
                    planes[c].append(v)

        params = []
        for plane in planes:
            plane.sort()
            lo = self._quantile(plane, self.low)
            hi = self._quantile(plane, self.high)
            params.append((lo, hi, 0.0 if lo == hi else hi - lo))

        stretch = self._stretch
        out = []
        for row in image:
            new_row = []
            for pixel in row:
                new_pixel = []
                for c in range(channels):
                    lo, hi, scale = params[c]
                    if lo == hi:
                        new_pixel.append(0.5)
                    else:
                        new_pixel.append(stretch(pixel[c], lo, hi, scale))
                new_row.append(new_pixel)
            out.append(new_row)
        return out
