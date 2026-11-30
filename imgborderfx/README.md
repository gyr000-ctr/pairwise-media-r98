# imgborderfx

## 题面（可直接粘贴）

边框特效（内缩 + 圆角 + 阴影）。约束：边框内缩量与半径解析 ≤1e-12 且不超出图像（可测）；圆角处 alpha 由距离场给出且权重和为 1（≤1e-12）；边框外逐像素 alpha 为 0（≤1e-12）；内缩 0 时不产生边框（恒等，≤1e-12）；100 万像素不超过 700 ms；非法内缩量可区分报错。 工作目录为仓库内的 imgborderfx/。 验收：cd imgborderfx && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgborderfx && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
