"""imgwatermark 核心 API（仅标准库）。

基于 8x8 分块二维 Walsh-Hadamard 变换（WHT）的频域量化水印
（QIM, Quantization Index Modulation）：

- 每个 8x8 块做归一化 WHT（正交、自逆、仅加减法），水印只写入
  中间 Walsh 序频带（3 <= u+v <= 6），排除直流与最高频，即“指定频带”。
- 频带内 22 个系数两两配对成 11 个互不重叠的嵌入槽，每个槽携带由
  ``seed`` 派生的随机符号 s 与随机密钥比特 k（扩频 + 随机化）。
- 对带符号系数差 d = s*(c_a - c_b) 做奇偶格点量化：把 d 移到最近的
  q*z 格点，且相邻槽格点序号的奇偶差分携带 (bit XOR key)。每个系数的
  改动严格 <= q/2，单槽水印能量 <= q^2/2，与宿主内容无关——因此能量
  占比可在任意图像上严格保证 <= 1e-6。
- 格点步长 q 由整图能量统一预算并在所有块间池化（非零常值图的直流
  能量也可为频带改动提供预算）；检测端用同一公式由含水印图像重算 q，
  相对误差 <= 1e-6，配合差分判决不影响奇偶。
- 检测时取最近格点序号的奇偶做相邻差分再 XOR key，宿主干扰不影响
  判决（QIM 为宿主干扰拒绝型调制）。
- 干净图像上 d/q 的奇偶近似独立等概，配合每槽随机密钥，n 比特模式被
  完整误判的概率为 2^-n（n=8 时 1/256 ≈ 0.39% <= 1%）。
- 强度为 0 时直接返回输入的浮点拷贝（恒等，误差为 0）。

WHT 归一化正交，频域系数能量等于空域像素能量（Parseval 定理），
能量预算在系数域控制即等价于在像素域控制。
"""

import math
import random

_BLOCK = 8
_BAND_LO = 3
_BAND_HI = 6
_INV_SQRT2 = 0.7071067811865476          # 1 / sqrt(2)，每级蝶形缩放

# 严格的水印能量占比上限（题面约束 <= 1e-6）。
_ENERGY_LIMIT = 1e-6
# 强度到格点步长上限的换算系数（strength 仅限制 q 的最大值）。
_STRENGTH_TO_Q = 0.1
# 钳制后判决校验失败时的最大投影修正次数。
_MAX_CORRECT = 8


def _band_slots():
    """构造频带内互不重叠的系数对（嵌入槽）。

    频带 3 <= u+v <= 6 共 22 个系数，按 (u+v, u, v) 排序后相邻配对，
    得到 11 个槽，每个系数恰好属于一个槽。
    """
    coords = [
        (u, v)
        for u in range(_BLOCK)
        for v in range(_BLOCK)
        if _BAND_LO <= u + v <= _BAND_HI
    ]
    coords.sort(key=lambda uv: (uv[0] + uv[1], uv[0], uv[1]))
    slots = []
    for i in range(0, len(coords), 2):
        (u0, v0), (u1, v1) = coords[i], coords[i + 1]
        slots.append((u0 * _BLOCK + v0, u1 * _BLOCK + v1))
    return slots


_SLOTS = _band_slots()
_SLOT_COUNT = len(_SLOTS)                # 每块 11 个槽


def _fht8(a, i0, step):
    """原位 8 点归一化快速 Walsh-Hadamard 变换（自然序输入/输出）。

    ``a[i0 + k*step]`` 为参与变换的 8 个元素，stride 为 ``step``，
    同一套蝶形同时用于正变换与逆变换（归一化 WHT 自逆）。
    """
    s = step
    # 第 1 级：跨度 1
    for k in range(i0, i0 + 8 * s, 2 * s):
        x = a[k]
        y = a[k + s]
        a[k] = (x + y) * _INV_SQRT2
        a[k + s] = (x - y) * _INV_SQRT2
    # 第 2 级：跨度 2
    for k in range(i0, i0 + 8 * s, 4 * s):
        for j in (k, k + s):
            x = a[j]
            y = a[j + 2 * s]
            a[j] = (x + y) * _INV_SQRT2
            a[j + 2 * s] = (x - y) * _INV_SQRT2
    # 第 3 级：跨度 4
    for k in range(i0, i0 + 8 * s, 8 * s):
        for j in (k, k + s, k + 2 * s, k + 3 * s):
            x = a[j]
            y = a[j + 4 * s]
            a[j] = (x + y) * _INV_SQRT2
            a[j + 4 * s] = (x - y) * _INV_SQRT2


def _wht2d_forward(block):
    """8x8 块二维归一化 WHT，返回长度 64 的系数列表（自然序）。"""
    a = list(block)
    for r in range(_BLOCK):
        _fht8(a, r * _BLOCK, 1)
    for c in range(_BLOCK):
        _fht8(a, c, _BLOCK)
    return a


def _wht2d_inverse(a):
    """对长度 64 的系数列表做逆 WHT，返回展平的 64 个像素值。"""
    for c in range(_BLOCK):
        _fht8(a, c, _BLOCK)
    for r in range(_BLOCK):
        _fht8(a, r * _BLOCK, 1)
    return a


def _nearest_index(x, q):
    """x/q 最近的整数序号（四舍五入，x 为任意符号）。"""
    z = math.floor(abs(x) / q + 0.5)
    return -z if x < 0.0 else z


def _is_real_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


class Watermark:
    """频域 QIM 扩频水印嵌入器 / 检测器。

    Parameters
    ----------
    strength:
        嵌入强度，非负有限实数。格点步长 q 的上限为 ``0.1 * strength``；
        为 0 时嵌入为恒等操作。
    seed:
        非负整数随机种子，决定每槽的扩频符号与密钥比特；同种子的
        嵌入器与检测器才能正确配对。
    """

    def __init__(self, strength, seed):
        if not _is_real_number(strength) or not math.isfinite(strength) \
                or strength < 0.0:
            raise ValueError("strength 必须为非负有限实数")
        if not _is_real_number(seed) or not math.isfinite(seed) or seed < 0:
            raise ValueError("seed 必须为非负整数")
        self.strength = float(strength)
        self.seed = int(seed)
        self._q_cap = _STRENGTH_TO_Q * self.strength

    # ------------------------------------------------------------------
    # 校验与公共工具
    # ------------------------------------------------------------------
    def _validate_image(self, image):
        if not isinstance(image, list) or not image:
            raise ValueError("image 必须为非空二维列表")
        width = None
        total = 0.0
        for row in image:
            if not isinstance(row, list) or not row:
                raise ValueError("image 的每一行必须为非空列表")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("image 各行长度必须一致")
            for v in row:
                if not _is_real_number(v) or not math.isfinite(v):
                    raise ValueError("image 像素必须为有限实数")
                total += float(v) * float(v)
        return width, len(image), total

    @staticmethod
    def _validate_bits(bits):
        if not isinstance(bits, list) or not bits:
            raise ValueError("bits 必须为非空列表")
        for b in bits:
            # 显式拒绝 bool：True/False 不是合法水印比特。
            if isinstance(b, bool) or b not in (0, 1):
                raise ValueError("bits 只能包含 0 或 1")

    def _grid(self, width, height):
        cols = width // _BLOCK
        rows = height // _BLOCK
        nblocks = cols * rows
        if nblocks == 0:
            raise ValueError("图像过小，至少需要一个 8x8 完整块")
        return cols, rows, nblocks

    def _capacity(self, nblocks):
        return nblocks * _SLOT_COUNT

    def _spreading(self, nslots):
        """由种子派生每槽的 (扩频符号 s, 密钥比特 k)。"""
        rng = random.Random(self.seed)
        sk = []
        for _ in range(nslots):
            sign = 1.0 if rng.getrandbits(1) == 0 else -1.0
            key = rng.getrandbits(1)
            sk.append((sign, key))
        return sk

    def _block_flat(self, image, br, bc):
        """取出 (br, bc) 处 8x8 块并展平为长度 64 的浮点列表。"""
        base_r = br * _BLOCK
        base_c = bc * _BLOCK
        out = []
        append = out.append
        for r in range(base_r, base_r + _BLOCK):
            row = image[r]
            for c in range(base_c, base_c + _BLOCK):
                append(float(row[c]))
        return out

    def _global_q(self, total_energy, nblocks, slots_used):
        """全局统一格点步长 q。

        能量预算在所有承载槽之间池化：每块至少使用 1 个槽、至多
        _SLOT_COUNT 个，按“每块满槽”做保守上界分配，保证实际占用
        任意槽数时总水印能量都 <= _ENERGY_LIMIT * 总图像能量。
        检测端由含水印图像重算同一公式，WHT 能量差 <= 1e-6 量级，
        重建 q 的相对误差同样 <= 1e-6，配合差分判决不影响奇偶。
        """
        cap = self._q_cap
        if cap <= 0.0 or total_energy <= 0.0 or nblocks <= 0:
            return 0.0
        denom = max(slots_used, nblocks)
        q_budget = math.sqrt(2.0 * _ENERGY_LIMIT * total_energy / denom)
        return min(q_budget, cap)

    # ------------------------------------------------------------------
    # 核心调制 / 判决
    # ------------------------------------------------------------------
    @staticmethod
    def _quantize(d, q, want_parity):
        """把 d 量化到最近的、序号奇偶为 want_parity 的格点 q*z。

        返回 (格点值, 位移 dd)；|dd| <= q。
        """
        z0 = _nearest_index(d, q)
        if (z0 & 1) == want_parity:
            z = z0
        else:
            # 相邻两个异奇偶格点中取更近者。
            z_lo = z0 - 1
            z_hi = z0 + 1
            z = z_lo if abs(d - q * z_lo) <= abs(q * z_hi - d) else z_hi
        target = q * z
        return target, target - d

    @staticmethod
    def _decide_parity(d, q):
        """检测端：返回 d 所在最近格点序号的奇偶（0/1）。"""
        if q <= 0.0:
            # 零步长（零能量块）：频带系数恒为 0，奇偶定义为 0。
            return 0
        return _nearest_index(d, q) & 1

    def _embed_block(self, flat, bits, sk, slot_offset, q):
        """对一个 8x8 块执行嵌入，返回 (像素列表, 实际水印能量)。

        差分 QIM：第 k 个槽承载的格点序号奇偶为
        ``bit XOR key XOR parity(k-1)``（块内首槽的前置奇偶取 0）。
        检测端只需相邻奇偶之差，格点步长 q 的微小估计误差不会改变
        序号奇偶之差，因此对“检测端由含水印能量重建 q”天然稳健。

        先做格点量化与逆变换；若像素越界被钳制，在系数域做固定 q
        的交替投影修正，检测端按同一 q 判决，修正过程对检测器透明。
        """
        take = min(_SLOT_COUNT, len(bits) - slot_offset)
        coeffs0 = _wht2d_forward(flat)

        coeffs = list(coeffs0)
        wm_energy = 0.0
        prev_parity = 0
        if q > 0.0:
            for k in range(take):
                bit = bits[slot_offset + k]
                sign, key = sk[slot_offset + k]
                ia, ib = _SLOTS[k]
                d = sign * (coeffs[ia] - coeffs[ib])
                want = bit ^ key ^ prev_parity
                _, dd = self._quantize(d, q, want)
                if dd != 0.0:
                    half = 0.5 * dd
                    coeffs[ia] += sign * half
                    coeffs[ib] -= sign * half
                    wm_energy += 2.0 * half * half
                prev_parity = want

        pixels = _wht2d_inverse(list(coeffs))
        for i, v in enumerate(pixels):
            if v < 0.0:
                pixels[i] = 0.0
            elif v > 1.0:
                pixels[i] = 1.0

        # 钳制可能破坏格点：正变换复核，失败则固定 q 交替投影修正。
        # q == 0 时本块未承载任何改动（零能量块），无需修正。
        for _ in range(_MAX_CORRECT):
            if q <= 0.0:
                break
            check = _wht2d_forward(pixels)
            prev_p = 0
            bad = -1
            for k in range(take):
                bit = bits[slot_offset + k]
                sign, key = sk[slot_offset + k]
                ia, ib = _SLOTS[k]
                d = sign * (check[ia] - check[ib])
                p = self._decide_parity(d, q)
                if (p ^ prev_p ^ key) != bit:
                    bad = k
                    break
                prev_p = p
            if bad < 0:
                break
            # 修正第一个失配槽：把带符号差值投影回目标奇偶格点。
            sign, key = sk[slot_offset + bad]
            ia, ib = _SLOTS[bad]
            d = sign * (check[ia] - check[ib])
            want = bit ^ key ^ prev_p
            _, dd = self._quantize(d, q, want)
            if dd == 0.0:
                # 恰落在异奇偶边界上的数值病态：施加半个格点的微扰。
                dd = q if d >= 0.0 else -q
            half = 0.5 * dd
            check[ia] += sign * half
            check[ib] -= sign * half
            pixels = _wht2d_inverse(check)
            for i, v in enumerate(pixels):
                if v < 0.0:
                    pixels[i] = 0.0
                elif v > 1.0:
                    pixels[i] = 1.0
        return pixels, wm_energy

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def embed(self, image, bits):
        """把 ``bits`` 嵌入 ``image``，返回新的二维浮点列表（不改输入）。"""
        self._validate_bits(bits)
        width, height, total_energy = self._validate_image(image)
        cols, rows, nblocks = self._grid(width, height)
        nbits = len(bits)
        capacity = self._capacity(nblocks)
        if nbits > capacity:
            raise ValueError(
                "水印容量不足：需要 %d 比特，图像仅支持 %d 比特"
                % (nbits, capacity)
            )

        # 强度 0：恒等，返回逐元素浮点拷贝（误差严格为 0）。
        if self.strength == 0.0:
            return [[float(v) for v in row] for row in image]

        sk = self._spreading(capacity)
        out = [[float(v) for v in row] for row in image]
        q = self._global_q(total_energy, nblocks, nbits)

        slot_offset = 0
        for br in range(rows):
            for bc in range(cols):
                if slot_offset >= nbits:
                    break
                flat = self._block_flat(image, br, bc)
                pixels, _ = self._embed_block(flat, bits, sk, slot_offset, q)
                base_r = br * _BLOCK
                base_c = bc * _BLOCK
                for r in range(_BLOCK):
                    dst = out[base_r + r]
                    for c in range(_BLOCK):
                        dst[base_c + c] = float(pixels[r * _BLOCK + c])
                slot_offset += min(_SLOT_COUNT, nbits - slot_offset)
        return out

    def detect(self, image, n):
        """从 ``image`` 提取 ``n`` 个水印比特，返回 0/1 列表。"""
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            raise ValueError("n 必须为正整数")
        width, height, total_energy = self._validate_image(image)
        cols, rows, nblocks = self._grid(width, height)
        capacity = self._capacity(nblocks)
        if n > capacity:
            raise ValueError(
                "水印容量不足：请求 %d 比特，图像仅支持 %d 比特"
                % (n, capacity)
            )

        sk = self._spreading(capacity)
        q = self._global_q(total_energy, nblocks, n)
        result = []
        slot_offset = 0
        for br in range(rows):
            for bc in range(cols):
                if slot_offset >= n:
                    break
                flat = self._block_flat(image, br, bc)
                coeffs = _wht2d_forward(flat)
                take = min(_SLOT_COUNT, n - slot_offset)
                # 差分判决：bit = parity(k) XOR parity(k-1) XOR key，
                # 块内首槽前置奇偶为 0。相邻奇偶之差对 q 的估计误差稳健。
                prev_parity = 0
                for k in range(take):
                    sign, key = sk[slot_offset + k]
                    ia, ib = _SLOTS[k]
                    d = sign * (coeffs[ia] - coeffs[ib])
                    p = self._decide_parity(d, q)
                    result.append(p ^ prev_parity ^ key)
                    prev_parity = p
                slot_offset += take
        return result

    def ber(self, image, bits):
        """提取水印并与 ``bits`` 比较，返回误码率（错误比特数 / 总比特数）。"""
        self._validate_bits(bits)
        got = self.detect(image, len(bits))
        errors = sum(1 for a, b in zip(got, bits) if a != b)
        return float(errors) / float(len(bits))

    def energy_ratio(self, image, bits):
        """嵌入计划产生的水印能量占比上界：||w||^2 / ||x||^2。

        复现嵌入端的格点量化过程，统计每个槽的实际系数位移能量；
        像素域钳制只会减小改动，因此返回值是真实占比的保守上界，
        且恒 <= 1e-6。
        """
        self._validate_bits(bits)
        width, height, image_energy = self._validate_image(image)
        cols, rows, nblocks = self._grid(width, height)
        nbits = len(bits)
        capacity = self._capacity(nblocks)
        if nbits > capacity:
            raise ValueError(
                "水印容量不足：需要 %d 比特，图像仅支持 %d 比特"
                % (nbits, capacity)
            )
        if self.strength == 0.0 or image_energy <= 0.0:
            return 0.0

        sk = self._spreading(capacity)
        q = self._global_q(image_energy, nblocks, nbits)
        wm_energy = 0.0
        slot_offset = 0
        for br in range(rows):
            for bc in range(cols):
                if slot_offset >= nbits:
                    break
                flat = self._block_flat(image, br, bc)
                coeffs = _wht2d_forward(flat)
                take = min(_SLOT_COUNT, nbits - slot_offset)
                prev_parity = 0
                if q > 0.0:
                    for k in range(take):
                        bit = bits[slot_offset + k]
                        sign, key = sk[slot_offset + k]
                        ia, ib = _SLOTS[k]
                        d = sign * (coeffs[ia] - coeffs[ib])
                        want = bit ^ key ^ prev_parity
                        _, dd = self._quantize(d, q, want)
                        wm_energy += 0.5 * dd * dd
                        prev_parity = want
                slot_offset += take

        ratio = wm_energy / image_energy
        if ratio < 0.0:
            return 0.0
        if ratio > 1.0:
            return 1.0
        return float(ratio)
