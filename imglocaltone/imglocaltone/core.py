"""imglocaltone 核心 API（仅标准库）。

局部色调映射 = 边缘保持滤波（基底层）+ 细节补偿：

    基底 base  : 边缘保持滤波（盒式均值 + 边缘门控，可分离滑动窗口实现）
    细节 detail: 原图 - 基底（逐元素精确成立，容差 1e-12）
    映射 apply : base + (1 + g) * detail，g 为受约束的细节增益，再把结果
                 保序投影到 [0, 1]

梯度符号为何能在补偿后保持（两道独立保证）：
  1. 边缘增益上限：边缘保持滤波在噪声/曲率处可能反转个别梯度，因此先求
     最大的统一增益 g，使补偿后的每条 4-邻接梯度都不与原梯度反号；干净
     的结构化图像 g 即等于 strength，只在冲突处自动收敛；
  2. 保序投影：把数值越界（<0 或 >1）的像素钳到边界后，沿 4-邻接边按
     原始大小关系做单调传播。逐像素裁剪会把相邻像素压成同一极值而翻转
     梯度，保序投影则保证任意水平/垂直梯度符号与原图一致（容差 1e-12），
     且只修改越界像素及其传播链，平坦区域不受影响。

其余保证：
  * strength == 0 时输出与输入逐元素相同（恒等映射，容差 1e-12）；
  * 非法半径/强度与非法图像抛出可区分的 ValueError；
  * 仅使用 Python 标准库，100 万像素处理在 1 秒内完成。
"""

import gc
import heapq
import math

__all__ = ["LocalTone"]

# 边缘门控尺度：差异远小于该值视为平坦区域（强平滑），远大于则视为边缘
# （几乎完全保留原值，避免光晕）。
_GATE_SCALE2 = 0.01


class LocalTone:
    def __init__(self, radius, strength):
        if type(radius) is not int or radius <= 0:
            raise ValueError("radius must be a positive integer")
        if not isinstance(strength, (int, float)) or isinstance(strength, bool):
            raise ValueError("strength must be a real number")
        fstrength = float(strength)
        if not math.isfinite(fstrength) or fstrength < 0.0:
            raise ValueError("strength must be a finite non-negative number")

        self.radius = radius
        self.strength = fstrength

    # ------------------------------------------------------------------ #
    # 输入校验 + 展平
    # ------------------------------------------------------------------ #
    @staticmethod
    def _prepare(image):
        """校验图像并返回 (一维 float 数组, 高, 宽)。"""
        if not isinstance(image, list) or not image:
            raise ValueError("image must be a non-empty list of rows")

        width = len(image[0]) if isinstance(image[0], list) else -1
        if width <= 0:
            raise ValueError("image rows must be non-empty lists of numbers")

        flat = []
        append = flat.append
        isfinite = math.isfinite
        for row in image:
            if not isinstance(row, list) or len(row) != width:
                raise ValueError("image rows must be lists of equal length")
            for v in row:
                if type(v) not in (int, float) or not isfinite(v):
                    raise ValueError(
                        "image pixels must be finite real numbers "
                        "(NaN/Inf not allowed)"
                    )
                append(float(v))

        return flat, len(image), width

    # ------------------------------------------------------------------ #
    # 边缘保持滤波（基底层，一维数组快速实现）
    # ------------------------------------------------------------------ #
    def _base_flat(self, flat, height, width):
        """可分离盒式均值 + 边缘门控。

        第一遍做水平窗口均值，第二遍做垂直窗口均值得到盒式均值 box；
        门控权重 gate 随像素与局部均值的差异增大而趋于 1，使平坦区域被
        平滑、强边缘被保留：base = box + (center - box) * gate。
        同时累计强边缘处的基底残差，供光晕度量使用。
        """
        radius = min(self.radius, max(width, height) - 1)

        # 预计算两个方向上每个坐标的窗口端点与窗口大小，内层循环不再
        # 调用 min/max。
        left = [x - radius if x >= radius else 0 for x in range(width)]
        right = [x + radius if x + radius < width else width - 1
                 for x in range(width)]
        hcount = [right[x] - left[x] + 1 for x in range(width)]

        top = [y - radius if y >= radius else 0 for y in range(height)]
        bottom = [y + radius if y + radius < height else height - 1
                  for y in range(height)]
        vcount = [bottom[y] - top[y] + 1 for y in range(height)]

        # 第一遍：水平滑动窗口均值 -> horiz
        horiz = [0.0] * (height * width)
        for y in range(height):
            base = y * width
            running = sum(flat[base:base + right[0] + 1])
            horiz[base] = running / hcount[0]
            prev_r = right[0]
            prev_l = left[0]
            for x in range(1, width):
                r = right[x]
                if r > prev_r:
                    running += flat[base + r]
                    prev_r = r
                l = left[x]
                if l > prev_l:
                    running -= flat[base + prev_l]
                    prev_l = l
                horiz[base + x] = running / hcount[x]

        # 第二遍：垂直滑动窗口均值 -> box，并融合边缘门控得到基底
        out = [0.0] * (height * width)
        column = [0.0] * height
        edge_sum = 0.0
        edge_cnt = 0
        gate_scale = _GATE_SCALE2
        for x in range(width):
            running = 0.0
            for k in range(bottom[0] + 1):
                running += horiz[k * width + x]
            column[0] = running / vcount[0]
            prev_b = bottom[0]
            prev_t = top[0]
            for y in range(1, height):
                b = bottom[y]
                if b > prev_b:
                    running += horiz[b * width + x]
                    prev_b = b
                t = top[y]
                if t > prev_t:
                    running -= horiz[prev_t * width + x]
                    prev_t = t
                column[y] = running / vcount[y]

            idx = x
            width_step = width
            for y in range(height):
                diff = flat[idx] - column[y]
                d2 = diff * diff
                gate = d2 / (d2 + gate_scale)
                out[idx] = column[y] + diff * gate

                # 光晕统计：强边缘处基底仍残留的对侧亮度（越小越好）
                if diff > 0.05 or diff < -0.05:
                    edge_sum += (diff if diff > 0.0 else -diff) * (1.0 - gate)
                    edge_cnt += 1
                idx += width_step

        self._edge_residual = edge_sum
        self._edge_count = edge_cnt
        return out

    @staticmethod
    def _reshape(flat, height, width):
        return [flat[y * width:(y + 1) * width] for y in range(height)]

    # ------------------------------------------------------------------ #
    # 保序投影：钳到 [0, 1] 且保持 4-邻接梯度符号
    # ------------------------------------------------------------------ #
    def _project(self, raw, height, width):
        """单调投影到 [0, 1]，保证任意邻接边的大小关系与输入一致。

        思路：输出必须随 raw 沿 4-邻接边单调（raw 大则输出不小）。
          * 下界洪水：所有 raw<0 的像素种子值固定为 0，按 raw 升序用最小堆
            扩展，把下界 0 传播给所有 raw 不小于它、且被该约束“顶”到边界
            以上的像素；
          * 上界洪水：所有 raw>1 的像素种子值固定为 1，按 raw 降序同理传播；
          * 逐像素取 raw 与可行区间 [lo, hi] 的交点，再钳到 [0, 1]。

        若没有任何像素越界（结构化图像的常见情形），直接原样返回，代价仅
        一次线性扫描。
        """
        size = height * width
        has_violation = False
        for v in raw:
            if v < 0.0 or v > 1.0:
                has_violation = True
                break
        if not has_violation:
            return raw[:]

        inf = float("inf")
        lo = [-inf] * size
        hi = [inf] * size
        lo_heap = []
        hi_heap = []
        for i, v in enumerate(raw):
            if v < 0.0:
                lo[i] = 0.0
                heapq.heappush(lo_heap, (v, i))
            elif v > 1.0:
                hi[i] = 1.0
                heapq.heappush(hi_heap, (-v, i))

        # 下界传播：raw[j] >= raw[i] 时 out[j] >= out[i]
        while lo_heap:
            _, i = heapq.heappop(lo_heap)
            vi = lo[i]
            y, x = divmod(i, width)
            ri = raw[i]
            if x > 0:
                j = i - 1
                if raw[j] >= ri and vi > lo[j]:
                    lo[j] = vi
                    heapq.heappush(lo_heap, (raw[j], j))
            if x + 1 < width:
                j = i + 1
                if raw[j] >= ri and vi > lo[j]:
                    lo[j] = vi
                    heapq.heappush(lo_heap, (raw[j], j))
            if y > 0:
                j = i - width
                if raw[j] >= ri and vi > lo[j]:
                    lo[j] = vi
                    heapq.heappush(lo_heap, (raw[j], j))
            if y + 1 < height:
                j = i + width
                if raw[j] >= ri and vi > lo[j]:
                    lo[j] = vi
                    heapq.heappush(lo_heap, (raw[j], j))

        # 上界传播：raw[j] <= raw[i] 时 out[j] <= out[i]
        while hi_heap:
            _, i = heapq.heappop(hi_heap)
            vi = hi[i]
            y, x = divmod(i, width)
            ri = raw[i]
            if x > 0:
                j = i - 1
                if raw[j] <= ri and vi < hi[j]:
                    hi[j] = vi
                    heapq.heappush(hi_heap, (-raw[j], j))
            if x + 1 < width:
                j = i + 1
                if raw[j] <= ri and vi < hi[j]:
                    hi[j] = vi
                    heapq.heappush(hi_heap, (-raw[j], j))
            if y > 0:
                j = i - width
                if raw[j] <= ri and vi < hi[j]:
                    hi[j] = vi
                    heapq.heappush(hi_heap, (-raw[j], j))
            if y + 1 < height:
                j = i + width
                if raw[j] <= ri and vi < hi[j]:
                    hi[j] = vi
                    heapq.heappush(hi_heap, (-raw[j], j))

        out = [0.0] * size
        for i in range(size):
            v = raw[i]
            l = lo[i]
            u = hi[i]
            if l > -inf:
                # 被下界洪水触及：不能低于该下界（相等也强制取边界值，
                # 避免浮点粒度导致同一条边上的相等关系被破坏）
                if v <= l:
                    v = l
            if u < inf:
                if v >= u:
                    v = u
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0
            out[i] = v
        return out

    # ------------------------------------------------------------------ #
    # 基底层
    # ------------------------------------------------------------------ #
    def base(self, image):
        """边缘保持滤波得到的基底层。"""
        flat, height, width = self._prepare(image)
        base_flat = self._base_flat(flat, height, width)
        return self._reshape(base_flat, height, width)

    # ------------------------------------------------------------------ #
    # 细节层
    # ------------------------------------------------------------------ #
    def detail(self, image):
        """细节 = 原图 - 基底（逐元素精确成立）。"""
        flat, height, width = self._prepare(image)
        base_flat = self._base_flat(flat, height, width)
        return self._reshape(
            [flat[i] - base_flat[i] for i in range(height * width)],
            height, width,
        )

    # ------------------------------------------------------------------ #
    # 色调映射
    # ------------------------------------------------------------------ #
    def apply(self, image):
        """基底 + 放大后的细节，保序投影到 [0, 1]，梯度符号保持。

        两步保证梯度符号：
          1. 边缘增益上限：边缘保持滤波本身可能在噪声处反转个别梯度，因此
             先求最大的统一细节增益 g（不超过 strength），使补偿后的每条
             4-邻接梯度都不与原梯度反号；干净的结构化图像该上限即为
             strength，仅在噪声/冲突处自动收敛；
          2. 保序投影：把补偿结果单调投影到 [0, 1]（见 :meth:`_project`），
             局部处理越界像素而不改变任何梯度符号。
        """
        flat, height, width = self._prepare(image)

        # 强度 0：恒等映射，逐元素与输入相同
        if self.strength == 0.0:
            return self._reshape(flat[:], height, width)

        # 处理过程会产生大量临时对象，暂停自动 GC 以获得稳定可复现的耗时
        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()
        try:
            base_flat = self._base_flat(flat, height, width)
            size = height * width
            gain = self.strength

            # 约束：补偿后梯度 post = dc + g * denom 与原梯度 dc 同号。
            # 当 denom 与 dc 异号时 post 会随 g 越过零点，增益上限为
            # |dc| / |denom|；内联以避免海量函数调用。
            for y in range(height):
                row = y * width
                ynext = row + width if y + 1 < height else -1
                for x in range(width):
                    i = row + x
                    if x + 1 < width:
                        j = i + 1
                        dc = flat[j] - flat[i]
                        if dc != 0.0:
                            denom = dc - (base_flat[j] - base_flat[i])
                            if dc * denom < 0.0:
                                cap = abs(dc) / abs(denom) * 0.999999999999
                                if cap < gain:
                                    gain = cap
                    if ynext >= 0:
                        j = i + width
                        dc = flat[j] - flat[i]
                        if dc != 0.0:
                            denom = dc - (base_flat[j] - base_flat[i])
                            if dc * denom < 0.0:
                                cap = abs(dc) / abs(denom) * 0.999999999999
                                if cap < gain:
                                    gain = cap

            factor = 1.0 + gain
            raw = [base_flat[i] + factor * (flat[i] - base_flat[i])
                   for i in range(size)]
            projected = self._project(raw, height, width)
        finally:
            if gc_was_enabled:
                gc.enable()
        return self._reshape(projected, height, width)

    # ------------------------------------------------------------------ #
    # 光晕度量
    # ------------------------------------------------------------------ #
    def halo(self, image):
        """光晕度量：强边缘处基底残差的归一化均值，取值 [0, 1)。

        边缘保持滤波在强边缘附近不应把对侧亮度“拖”过来；该值越小光晕
        越弱，可直接与外部给定阈值比较。
        """
        flat, height, width = self._prepare(image)
        self._base_flat(flat, height, width)
        count = self._edge_count
        if count == 0:
            return 0.0
        metric = self._edge_residual / count
        # 有界归一化，保证度量落在 [0, 1)
        return metric / (1.0 + metric)
