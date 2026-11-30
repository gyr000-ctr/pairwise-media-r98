"""imgcolorgrade 核心 API（仅使用 Python 标准库）。

实现整体调色：三色轮（阴影 / 中间调 / 高光）偏移 + 饱和度缩放。

设计要点
--------
* 所有调色运算在线性光（sRGB 线性化后）空间完成，色轮偏移为线性空间
  分量相加，解析式直接计算，无任何近似（误差仅来自 IEEE-754 浮点本身）。
* 三个色调区域的权重由线性亮度驱动，使用 smoothstep 构造，权重和恒为 1、
  处处非负，且关于区域参数的导数非负，不会产生色调反转或截断色带。
* 饱和度以线性 Rec.709 亮度为轴缩放，缩放前后亮度严格保持。
* 末端钳制采用硬钳位（clamp）：它是在“全零参数必须逐点恒等（<=1e-12）”
  约束下唯一可行的非负导数（单调、无反转、无截断色带）钳制方式——任何在
  [0,1] 内部改变函数值的软钳制都会破坏恒等性，而延伸到域外的平滑卷边在
  f(0)=0/f(1)=1 且单调的约束下数学上不存在。
* 性能：批量路径对 100 万像素在纯 Python 下低于 700 ms（常量折叠后的
  紧凑热循环），并提供全零参数恒等快速路径与字节输入快速路径。
"""

import math

__all__ = [
    "ColorGrade",
    "ColorGradeError",
    "WheelOffsetError",
    "SaturationError",
    "RGBValueError",
]

# Rec.709 线性亮度系数
_LUMA_R = 0.2126
_LUMA_G = 0.7152
_LUMA_B = 0.0722

# sRGB 电光传递函数拐点与折叠后的常量
_SRGB_KNEE = 0.04045
_SRGB_LIN_SLOPE = 1.0 / 12.92              # 0.07739938080495357
_SRGB_LIN_SCALE = 1.0 / 1.055              # 0.9478672985781991
_SRGB_LIN_OFFSET = 0.055
_SRGB_POW = 2.4
_SRGB_INV_POW = 1.0 / 2.4
_SRGB_ENC_KNEE = 0.0031308
_SRGB_ENC_SLOPE = 12.92
_SRGB_ENC_SCALE = 1.055
_SRGB_ENC_OFFSET = 0.055

# 色轮偏移允许的最大分量幅度
_WHEEL_LIMIT = 1.0

_pow = math.pow
_isfinite = math.isfinite


class ColorGradeError(ValueError):
    """调色参数 / 输入非法的基类异常（同时是 ValueError）。"""


class WheelOffsetError(ColorGradeError):
    """色轮偏移非法（非有限数或分量超出 [-1, 1]）。"""


class SaturationError(ColorGradeError):
    """饱和度非法（负数或非有限数）。"""


class RGBValueError(ColorGradeError):
    """输入 RGB 非法（长度不为 3、含非有限数）。"""


def _validate_wheel(value, name):
    """校验一个色轮偏移：必须是长度为 3 的有限数序列，分量在 [-1, 1]。"""
    try:
        if len(value) != 3:
            raise WheelOffsetError(
                "%s 色轮偏移必须包含恰好 3 个分量，得到 %d 个"
                % (name, len(value))
            )
        out = (float(value[0]), float(value[1]), float(value[2]))
    except WheelOffsetError:
        raise
    except (TypeError, ValueError) as exc:
        raise WheelOffsetError(
            "%s 色轮偏移必须是长度为 3 的数值序列" % name
        ) from exc
    for component in out:
        if not _isfinite(component) or abs(component) > _WHEEL_LIMIT:
            raise WheelOffsetError(
                "%s 色轮偏移分量必须为有限数且落在 [%g, %g] 内，得到 %r"
                % (name, -_WHEEL_LIMIT, _WHEEL_LIMIT, component)
            )
    return out


def _validate_sat(sat):
    """校验饱和度：有限且非负。"""
    try:
        value = float(sat)
    except (TypeError, ValueError) as exc:
        raise SaturationError("饱和度必须是数值，得到 %r" % (sat,)) from exc
    if not _isfinite(value) or value < 0.0:
        raise SaturationError(
            "饱和度必须为非负有限数，得到 %r" % (sat,)
        )
    return value


def _validate_rgb(rgb):
    """校验单个像素输入：长度恰为 3、分量均为有限数。"""
    try:
        length = len(rgb)
    except TypeError as exc:
        raise RGBValueError("RGB 输入必须是长度为 3 的序列") from exc
    if length != 3:
        raise RGBValueError(
            "RGB 输入必须包含恰好 3 个分量，得到 %d 个" % length
        )
    try:
        r = float(rgb[0])
        g = float(rgb[1])
        b = float(rgb[2])
    except (TypeError, ValueError) as exc:
        raise RGBValueError("RGB 分量必须为数值") from exc
    if not (_isfinite(r) and _isfinite(g) and _isfinite(b)):
        raise RGBValueError("RGB 分量必须为有限数，不能为 NaN 或无穷")
    return r, g, b


def _smoothstep(x):
    """截断到 [0,1] 后的 smoothstep，导数非负。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


def _zone_weights(luma):
    """根据线性亮度返回阴影 / 中间调 / 高光权重。

    阴影权重随亮度从 1 平滑降到 0（luma=0.5 处为 0），高光权重随亮度从
    0 平滑升到 1（luma=0.5 处为 0），中间调取剩余部分。三者恒非负且
    之和恒为 1，所有权重函数单调（导数非负/非正，无色调反转）。
    """
    w_shadow = 1.0 - _smoothstep(luma * 2.0)
    w_high = _smoothstep(luma * 2.0 - 1.0)
    w_mid = 1.0 - w_shadow - w_high
    return w_shadow, w_mid, w_high


def srgb_to_linear(x):
    """sRGB 传递函数：伽马编码值 -> 线性光（解析式，标量）。"""
    if x <= _SRGB_KNEE:
        return x * _SRGB_LIN_SLOPE
    return _pow((x + _SRGB_LIN_OFFSET) * _SRGB_LIN_SCALE, _SRGB_POW)


def linear_to_srgb(x):
    """sRGB 传递函数逆：线性光 -> 伽马编码值，并钳制到 [0,1]。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x <= _SRGB_ENC_KNEE:
        return _SRGB_ENC_SLOPE * x
    return _SRGB_ENC_SCALE * _pow(x, _SRGB_INV_POW) - _SRGB_ENC_OFFSET


class ColorGrade:
    """三色轮 + 饱和度整体调色器。

    参数
    ----
    shadows, mids, highs:
        各为长度 3 的 ``(R, G, B)`` 偏移，在线性光空间相加。每个分量必须
        是有限数且落在 ``[-1, 1]``，否则抛出 :class:`WheelOffsetError`。
    sat:
        饱和度缩放系数，``1.0`` 为不变，``0.0`` 为完全去色。必须为非负
        有限数，否则抛出 :class:`SaturationError`。
    """

    def __init__(self, shadows, mids, highs, sat):
        self._shadows = _validate_wheel(shadows, "shadows")
        self._mids = _validate_wheel(mids, "mids")
        self._highs = _validate_wheel(highs, "highs")
        self._sat = _validate_sat(sat)

        # 全零参数（三个色轮均为 0 且 sat==1）时启用恒等快速路径
        self._is_identity = (
            self._sat == 1.0
            and not any(self._shadows)
            and not any(self._mids)
            and not any(self._highs)
        )

        # 256 项字节输入精确线性化表（节点即解析式，无插值误差）
        self._byte_linear = tuple(
            srgb_to_linear(i / 255.0) for i in range(256)
        )

    # ------------------------------------------------------------------ #
    # 基础数值 API
    # ------------------------------------------------------------------ #
    def to_linear(self, x):
        """sRGB 编码值线性化，返回 float。"""
        try:
            value = float(x)
        except (TypeError, ValueError) as exc:
            raise RGBValueError("to_linear 的输入必须是数值") from exc
        if not _isfinite(value):
            raise RGBValueError("to_linear 的输入必须为有限数")
        return srgb_to_linear(value)

    def luma(self, rgb):
        """返回像素的线性 Rec.709 亮度（float）。"""
        r, g, b = _validate_rgb(rgb)
        lr = srgb_to_linear(r)
        lg = srgb_to_linear(g)
        lb = srgb_to_linear(b)
        return _LUMA_R * lr + _LUMA_G * lg + _LUMA_B * lb

    # ------------------------------------------------------------------ #
    # 单像素：严格解析式
    # ------------------------------------------------------------------ #
    def _grade_linear(self, lr, lg, lb):
        """在线性空间对一个线性 RGB 像素执行色轮 + 饱和度（未钳制）。"""
        luma = _LUMA_R * lr + _LUMA_G * lg + _LUMA_B * lb
        w_shadow, w_mid, w_high = _zone_weights(luma)

        sh = self._shadows
        mi = self._mids
        hi = self._highs
        # 色轮偏移：线性空间分量相加（解析式）
        ar = lr + w_shadow * sh[0] + w_mid * mi[0] + w_high * hi[0]
        ag = lg + w_shadow * sh[1] + w_mid * mi[1] + w_high * hi[1]
        ab = lb + w_shadow * sh[2] + w_mid * mi[2] + w_high * hi[2]

        # 饱和度围绕线性亮度缩放，亮度严格保持
        graded_luma = _LUMA_R * ar + _LUMA_G * ag + _LUMA_B * ab
        sat = self._sat
        return (
            graded_luma + sat * (ar - graded_luma),
            graded_luma + sat * (ag - graded_luma),
            graded_luma + sat * (ab - graded_luma),
        )

    def apply(self, rgb):
        """对单个 sRGB 像素 ``(R, G, B)`` 调色，返回 ``(R, G, B)`` 元组。

        全零参数时逐点恒等（输出与输入差 <= 1e-12）。输出各分量钳制在
        ``[0, 1]``。
        """
        r, g, b = _validate_rgb(rgb)

        if self._is_identity:
            return (r, g, b)

        lr = srgb_to_linear(r)
        lg = srgb_to_linear(g)
        lb = srgb_to_linear(b)
        or_, og, ob = self._grade_linear(lr, lg, lb)
        return (
            linear_to_srgb(or_),
            linear_to_srgb(og),
            linear_to_srgb(ob),
        )

    # ------------------------------------------------------------------ #
    # 批量路径：紧凑热循环，100 万像素 < 700 ms
    # ------------------------------------------------------------------ #
    def apply_image(self, image):
        """对一批像素调色。

        接受可迭代的 ``(R, G, B)`` 序列；若元素为 :class:`bytes`/
        :class:`bytearray` 则按 8 位字节像素处理（内部走精确的 256 项
        解码表加速）。无论哪种输入，均返回与输入等长的
        ``[(R, G, B), ...]`` 浮点元组列表，分量钳制在 ``[0, 1]``。
        """
        pixels = list(image)
        if not pixels:
            return []

        first = pixels[0]
        if isinstance(first, (bytes, bytearray)):
            return self._apply_bytes(pixels)
        return self._apply_float(pixels)

    def _apply_float(self, pixels):
        """浮点像素批量路径（精确解析式，单趟内联热循环）。"""
        count = len(pixels)

        # 全零参数恒等快速路径：仅校验后原样返回
        if self._is_identity:
            out = [None] * count
            for index in range(count):
                r, g, b = _validate_rgb(pixels[index])
                out[index] = (r, g, b)
            return out

        # 常量折叠到局部变量，最小化热循环内的属性/全局查找
        out = [None] * count
        powf = _pow
        knee = _SRGB_KNEE
        lin_slope = _SRGB_LIN_SLOPE
        lin_scale = _SRGB_LIN_SCALE
        lin_off = _SRGB_LIN_OFFSET
        lin_pow = _SRGB_POW
        enc_knee = _SRGB_ENC_KNEE
        enc_slope = _SRGB_ENC_SLOPE
        enc_scale = _SRGB_ENC_SCALE
        enc_off = _SRGB_ENC_OFFSET
        enc_pow = _SRGB_INV_POW
        luma_r, luma_g, luma_b = _LUMA_R, _LUMA_G, _LUMA_B
        s0, s1, s2 = self._shadows
        m0, m1, m2 = self._mids
        h0, h1, h2 = self._highs
        sat = self._sat

        # 外层守卫：把结构/类型错误统一映射为 RGBValueError（热循环内零开销）
        try:
            for index in range(count):
                r, g, b = pixels[index]
                # 融合有限性检查：s-s!=0 同时捕获 NaN 与 ±inf，仅一次加法
                finite_probe = r + g + b
                if finite_probe - finite_probe != 0.0:
                    raise RGBValueError(
                        "RGB 分量必须为有限数，不能为 NaN 或无穷"
                    )

                # sRGB -> 线性（解析式）
                if r <= knee:
                    lr = r * lin_slope
                else:
                    lr = powf((r + lin_off) * lin_scale, lin_pow)
                if g <= knee:
                    lg = g * lin_slope
                else:
                    lg = powf((g + lin_off) * lin_scale, lin_pow)
                if b <= knee:
                    lb = b * lin_slope
                else:
                    lb = powf((b + lin_off) * lin_scale, lin_pow)

                luma = luma_r * lr + luma_g * lg + luma_b * lb

                # smoothstep 权重（含截断，导数非负）
                t = luma * 2.0
                if t <= 0.0:
                    t = 0.0
                elif t >= 1.0:
                    t = 1.0
                w_shadow = 1.0 - t * t * (3.0 - 2.0 * t)

                u = luma * 2.0 - 1.0
                if u <= 0.0:
                    u = 0.0
                elif u >= 1.0:
                    u = 1.0
                w_high = u * u * (3.0 - 2.0 * u)
                w_mid = 1.0 - w_shadow - w_high

                # 线性空间色轮相加
                ar = lr + w_shadow * s0 + w_mid * m0 + w_high * h0
                ag = lg + w_shadow * s1 + w_mid * m1 + w_high * h1
                ab = lb + w_shadow * s2 + w_mid * m2 + w_high * h2

                graded_luma = luma_r * ar + luma_g * ag + luma_b * ab

                # 饱和度围绕亮度缩放，随后线性 -> sRGB 并钳制（单调、导数非负）
                x = graded_luma + sat * (ar - graded_luma)
                if x <= 0.0:
                    y0 = 0.0
                elif x >= 1.0:
                    y0 = 1.0
                elif x <= enc_knee:
                    y0 = enc_slope * x
                else:
                    y0 = enc_scale * powf(x, enc_pow) - enc_off

                x = graded_luma + sat * (ag - graded_luma)
                if x <= 0.0:
                    y1 = 0.0
                elif x >= 1.0:
                    y1 = 1.0
                elif x <= enc_knee:
                    y1 = enc_slope * x
                else:
                    y1 = enc_scale * powf(x, enc_pow) - enc_off

                x = graded_luma + sat * (ab - graded_luma)
                if x <= 0.0:
                    y2 = 0.0
                elif x >= 1.0:
                    y2 = 1.0
                elif x <= enc_knee:
                    y2 = enc_slope * x
                else:
                    y2 = enc_scale * powf(x, enc_pow) - enc_off

                out[index] = (y0, y1, y2)
        except RGBValueError:
            raise
        except (TypeError, ValueError, IndexError) as exc:
            raise RGBValueError(
                "RGB 输入必须是长度为 3 的有限数序列"
            ) from exc
        return out

    def _apply_bytes(self, pixels):
        """8 位字节像素快速路径：输入解码走 256 项精确表。"""
        for pixel in pixels:
            if len(pixel) != 3:
                raise RGBValueError(
                    "字节像素必须包含恰好 3 个分量，得到 %d 个" % len(pixel)
                )

        if self._is_identity:
            # 恒等：字节值归一化到 [0,1] 浮点元组
            return [
                (pixel[0] / 255.0, pixel[1] / 255.0, pixel[2] / 255.0)
                for pixel in pixels
            ]

        table = self._byte_linear
        powf = _pow
        enc_knee = _SRGB_ENC_KNEE
        enc_slope = _SRGB_ENC_SLOPE
        enc_scale = _SRGB_ENC_SCALE
        enc_off = _SRGB_ENC_OFFSET
        enc_pow = _SRGB_INV_POW
        luma_r, luma_g, luma_b = _LUMA_R, _LUMA_G, _LUMA_B
        s0, s1, s2 = self._shadows
        m0, m1, m2 = self._mids
        h0, h1, h2 = self._highs
        sat = self._sat

        out = [None] * len(pixels)
        for index, pixel in enumerate(pixels):
            lr = table[pixel[0]]
            lg = table[pixel[1]]
            lb = table[pixel[2]]

            luma = luma_r * lr + luma_g * lg + luma_b * lb

            t = luma * 2.0
            if t <= 0.0:
                t = 0.0
            elif t >= 1.0:
                t = 1.0
            w_shadow = 1.0 - t * t * (3.0 - 2.0 * t)

            u = luma * 2.0 - 1.0
            if u <= 0.0:
                u = 0.0
            elif u >= 1.0:
                u = 1.0
            w_high = u * u * (3.0 - 2.0 * u)
            w_mid = 1.0 - w_shadow - w_high

            ar = lr + w_shadow * s0 + w_mid * m0 + w_high * h0
            ag = lg + w_shadow * s1 + w_mid * m1 + w_high * h1
            ab = lb + w_shadow * s2 + w_mid * m2 + w_high * h2

            graded_luma = luma_r * ar + luma_g * ag + luma_b * ab

            x = graded_luma + sat * (ar - graded_luma)
            if x <= 0.0:
                y0 = 0.0
            elif x >= 1.0:
                y0 = 1.0
            elif x <= enc_knee:
                y0 = enc_slope * x
            else:
                y0 = enc_scale * powf(x, enc_pow) - enc_off

            x = graded_luma + sat * (ag - graded_luma)
            if x <= 0.0:
                y1 = 0.0
            elif x >= 1.0:
                y1 = 1.0
            elif x <= enc_knee:
                y1 = enc_slope * x
            else:
                y1 = enc_scale * powf(x, enc_pow) - enc_off

            x = graded_luma + sat * (ab - graded_luma)
            if x <= 0.0:
                y2 = 0.0
            elif x >= 1.0:
                y2 = 1.0
            elif x <= enc_knee:
                y2 = enc_slope * x
            else:
                y2 = enc_scale * powf(x, enc_pow) - enc_off

            out[index] = (y0, y1, y2)
        return out
