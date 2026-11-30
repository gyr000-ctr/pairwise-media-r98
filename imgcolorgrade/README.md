# imgcolorgrade

## 题面（可直接粘贴）

整体调色（三色轮 + 饱和度）。约束：三色轮偏移在线性空间相加且与解析式 ≤1e-12；饱和度缩放保持亮度（≤1e-6）；全零参数恒等（≤1e-12）；输出钳制到 [0,1] 且不产生截断色带（导数非负）；100 万像素不超过 700 ms；非法色轮偏移可区分报错。 工作目录为仓库内的 imgcolorgrade/。 验收：cd imgcolorgrade && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgcolorgrade && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
