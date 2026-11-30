# imgwatermark

## 题面（可直接粘贴）

水印嵌入（频域 + 可检测性）。约束：水印写入指定频带且能量占比 ≤1e-6（不可见，可测）；检测器在无水印图上误检率 ≤1%（可测）；嵌入后可无损提取且误码率 ≤1%；强度 0 时恒等（≤1e-12）；100 万像素不超过 900 ms；非法强度可区分报错。 工作目录为仓库内的 imgwatermark/。 验收：cd imgwatermark && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgwatermark && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
