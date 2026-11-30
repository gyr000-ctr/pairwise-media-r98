"""imgborderfx 核心 API（仅使用 Python 标准库）。

边框特效 = 内缩 + 圆角 + 软边（阴影）：

* 图像被一个内缩 ``inset`` 像素、四角半径 ``radius`` 的圆角矩形窗口覆盖；
  ``alpha(w, h, x, y)`` 给出该窗口在像素 ``(x, y)`` 处的覆盖率（1 在窗口内，
  0 在窗口外），圆角/边缘处由有符号距离场（SDF）给出软过渡。
* 过渡宽度由 ``softness`` 控制：``alpha`` 在距边界 ``±softness/2`` 的范围内
  从 1 线性降到 0，边界上恰为 0.5；``softness == 0`` 时为硬边。
* ``alpha_row(y)`` 返回同一行上互补层（边框/背景层）的权重
  ``1 - alpha``，因此逐像素权重和恒为 1（分割单位分解）。
* ``apply(image)`` 把图像合成到取值为 0 的边框层上：
  ``out = image * alpha + 0 * (1 - alpha)``，即圆角内缩窗口外的像素变为 0。
  内缩为 0 时不产生边框，``apply`` 恒等（逐元素 ≤1e-12，实现为精确拷贝）。

几何约定
--------
像素 ``(x, y)`` 的采样点取像素中心 ``(x + 0.5, y + 0.5)``；图像中心为
``(w/2, h/2)``。内缩量与半径在超出图像时按解析方式裁剪到图像内
（``effective_inset`` / ``effective_radius``），因此任意尺寸下几何都不越界。

误差
----
构造参数原样保存为 ``float``，解析值与输入之差为 0（≤1e-12）。``alpha``
仅做四则运算、``math.hypot`` 与钳位，结果为确定性的 ``float``。
"""

import math

__all__ = ["BorderFx"]

#: ``alpha_row`` 未显式给出尺寸时使用的参考画布尺寸（与参考图像 8x8 一致）。
DEFAULT_ROW_W = 8
DEFAULT_ROW_H = 8


def _real(name, value, minimum, strictly_positive):
    """校验实数参数并返回 ``float``。

    非数值抛 ``TypeError``；NaN/无穷或越界抛 ``ValueError``，错误信息中带
    参数名与非法值，便于区分是哪一类非法输入。
    """
    if not isinstance(value, (int, float)):
        raise TypeError(
            "{} must be a real number, got {!r}".format(name, type(value).__name__)
        )
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("{} must be finite, got {!r}".format(name, v))
    if strictly_positive:
        if v <= minimum:
            raise ValueError("{} must be positive, got {!r}".format(name, v))
    elif v < minimum:
        raise ValueError(
            "{} must be non-negative, got {!r}".format(name, v)
        )
    return v


def _dim(name, value):
    """校验图像尺寸：必须是正整数（允许 3.0 这类整值浮点）。"""
    if not isinstance(value, (int, float)):
        raise TypeError(
            "{} must be an integer, got {!r}".format(name, type(value).__name__)
        )
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("{} must be finite, got {!r}".format(name, value))
        if value != int(value):
            raise ValueError("{} must be an integer, got {!r}".format(name, value))
        value = int(value)
    if value <= 0:
        raise ValueError("{} must be positive, got {!r}".format(name, value))
    return value


def _dimensions(w, h):
    return _dim("w", w), _dim("h", h)


def _index(name, value, size):
    """校验像素坐标：整数值且落在 ``[0, size)``。"""
    if not isinstance(value, (int, float)):
        raise TypeError(
            "{} must be a number, got {!r}".format(name, type(value).__name__)
        )
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("{} must be finite, got {!r}".format(name, value))
        if value != int(value):
            raise ValueError(
                "{} must be an integer pixel index, got {!r}".format(name, value)
            )
        value = int(value)
    if value < 0 or value >= size:
        raise ValueError(
            "{} out of range [0, {}): {!r}".format(name, size, value)
        )
    return value


class BorderFx:
    """内缩圆角边框特效。

    Parameters
    ----------
    inset:
        边框/窗口相对图像边缘的内缩量（像素，非负实数）。
    radius:
        圆角半径（像素，必须为正；超过可用空间时按图像尺寸裁剪）。
    softness:
        边缘过渡宽度（像素，非负）。0 表示硬边。
    """

    def __init__(self, inset, radius, softness):
        self.inset = _real("inset", inset, 0.0, False)
        self.radius = _real("radius", radius, 0.0, True)
        self.softness = _real("softness", softness, 0.0, False)

    # ------------------------------------------------------------------
    # 几何
    # ------------------------------------------------------------------
    def effective_inset(self, w, h):
        """返回裁剪到图像内的内缩量（解析值，不越界）。"""
        w, h = _dimensions(w, h)
        return min(self.inset, w * 0.5, h * 0.5)

    def effective_radius(self, w, h):
        """返回裁剪到可用空间的圆角半径（解析值，不越界）。"""
        w, h = _dimensions(w, h)
        se = min(self.inset, w * 0.5, h * 0.5)
        return max(0.0, min(self.radius, w * 0.5 - se, h * 0.5 - se))

    def _coverage(self, qx, qy, r):
        """由 SDF 的直角区距离 ``(qx, qy)`` 与半径 ``r`` 求覆盖率。"""
        soft = self.softness
        if qx == 0.0:
            d = qy - r
        elif qy == 0.0:
            d = qx - r
        else:
            d = math.hypot(qx, qy) - r
        if soft == 0.0:
            return 1.0 if d <= 0.0 else 0.0
        c = 0.5 - d / soft
        if c <= 0.0:
            return 0.0
        if c >= 1.0:
            return 1.0
        return c

    def alpha(self, w, h, x, y):
        """返回像素 ``(x, y)`` 处圆角内缩窗口的覆盖率 ``alpha``（``float``）。"""
        w, h = _dimensions(w, h)
        x = _index("x", x, w)
        y = _index("y", y, h)
        if self.inset == 0.0:
            # 内缩 0：不产生边框，窗口覆盖整幅图像（恒等）。
            return 1.0
        hw = w * 0.5
        hh = h * 0.5
        se = min(self.inset, hw, hh)
        a = hw - se
        b = hh - se
        r = min(self.radius, a, b)
        ar = a - r
        qx = abs(x + 0.5 - hw) - ar
        if qx < 0.0:
            qx = 0.0
        qy = abs(y + 0.5 - hh) - (b - r)
        if qy < 0.0:
            qy = 0.0
        return self._coverage(qx, qy, r)

    def alpha_row(self, y, w=DEFAULT_ROW_W, h=DEFAULT_ROW_H):
        """返回第 ``y`` 行互补层（边框层）的权重行 ``[1 - alpha(x, y)]``。

        每个像素上 ``alpha + alpha_row == 1``（误差远小于 1e-12）。默认尺寸为
        8x8 参考画布，调用方可显式传入 ``w`` / ``h``。
        """
        w, h = _dimensions(w, h)
        y = _index("y", y, h)
        if self.inset == 0.0:
            return [0.0] * w
        hw = w * 0.5
        hh = h * 0.5
        se = min(self.inset, hw, hh)
        a = hw - se
        b = hh - se
        r = min(self.radius, a, b)
        ar = a - r
        qy = abs(y + 0.5 - hh) - (b - r)
        if qy < 0.0:
            qy = 0.0
        coverage = self._coverage
        row = []
        append = row.append
        for x in range(w):
            qx = abs(x + 0.5 - hw) - ar
            if qx < 0.0:
                qx = 0.0
            append(1.0 - coverage(qx, qy, r))
        return row

    # ------------------------------------------------------------------
    # 应用
    # ------------------------------------------------------------------
    def _row_profile(self, w, h, y):
        """返回 ``(prof, kind)``：第 ``y`` 行的覆盖率行。

        ``kind`` 为 0 表示整行 alpha 为 0，1 表示整行为 1，2 表示需要逐像素
        求值；整行常量的情况直接返回常量列表，避免无谓的距离场计算。
        """
        soft = self.softness
        if self.inset == 0.0:
            return [1.0] * w, 1
        hw = w * 0.5
        hh = h * 0.5
        se = min(self.inset, hw, hh)
        a = hw - se
        b = hh - se
        r = min(self.radius, a, b)
        ar = a - r
        qy = abs(y + 0.5 - hh) - (b - r)
        if qy < 0.0:
            qy = 0.0
        if soft == 0.0:
            if qy > r:
                return [0.0] * w, 0
        elif qy - r >= soft * 0.5:
            # 即使 qx == 0（d = qy - r）也已完全落在窗口外。
            return [0.0] * w, 0

        n = (w + 1) >> 1
        left = [0.0] * n
        all_one = True
        all_zero = True
        hypot = math.hypot
        if soft == 0.0:
            for x in range(n):
                px = x + 0.5 - hw
                qx = (px if px >= 0.0 else -px) - ar
                if qx < 0.0:
                    qx = 0.0
                if qx == 0.0:
                    d = qy - r
                elif qy == 0.0:
                    d = qx - r
                else:
                    d = hypot(qx, qy) - r
                al = 1.0 if d <= 0.0 else 0.0
                left[x] = al
                if al != 1.0:
                    all_one = False
                if al != 0.0:
                    all_zero = False
        else:
            for x in range(n):
                px = x + 0.5 - hw
                qx = (px if px >= 0.0 else -px) - ar
                if qx < 0.0:
                    qx = 0.0
                if qx == 0.0:
                    d = qy - r
                elif qy == 0.0:
                    d = qx - r
                else:
                    d = hypot(qx, qy) - r
                c = 0.5 - d / soft
                if c <= 0.0:
                    al = 0.0
                elif c >= 1.0:
                    al = 1.0
                else:
                    al = c
                left[x] = al
                if al != 1.0:
                    all_one = False
                if al != 0.0:
                    all_zero = False

        if all_one:
            return [1.0] * w, 1
        if all_zero:
            return [0.0] * w, 0
        # 距离场关于图像中心左右对称，镜像左半行得到整行。
        return left + [left[w - 1 - x] for x in range(n, w)], 2

    def apply(self, image):
        """对灰度二维图像应用边框特效，返回同尺寸的 ``float`` 二维列表。

        输入不会被修改。像素值必须是有限实数；NaN/无穷或残缺的行会报错。
        """
        rows = _validate_image(image)
        h = len(rows)
        w = len(rows[0])
        if self.inset == 0.0:
            # 不产生边框：精确恒等（乘 1.0 也不改变有限浮点值）。
            return [[float(v) for v in row] for row in rows]

        out = []
        append = out.append
        cache = {}
        last = h - 1
        for y in range(h):
            key = y if y <= last - y else last - y
            entry = cache.get(key)
            if entry is None:
                entry = self._row_profile(w, h, key)
                cache[key] = entry
            prof, kind = entry
            row = rows[y]
            if kind == 1:
                append([float(v) for v in row])
            elif kind == 0:
                append([0.0] * w)
            else:
                append([v * p for v, p in zip(row, prof)])
        return out


def _validate_image(image):
    """校验并返回图像行列表；不复制像素。"""
    if not isinstance(image, (list, tuple)):
        raise TypeError(
            "image must be a list of rows, got {!r}".format(type(image).__name__)
        )
    if not image:
        raise ValueError("image must not be empty")
    width = None
    rows = []
    isfinite = math.isfinite
    for row in image:
        if not isinstance(row, (list, tuple)):
            raise TypeError(
                "each image row must be a list of pixel values, got {!r}".format(
                    type(row).__name__
                )
            )
        if width is None:
            width = len(row)
            if width == 0:
                raise ValueError("image rows must not be empty")
        elif len(row) != width:
            raise ValueError(
                "ragged image: expected {} pixels per row, got {}".format(
                    width, len(row)
                )
            )
        for v in row:
            if not isinstance(v, (int, float)):
                raise TypeError(
                    "pixel values must be int or float, got {!r}".format(
                        type(v).__name__
                    )
                )
            if not isfinite(v):
                raise ValueError("image contains a non-finite pixel value")
        rows.append(row)
    return rows
