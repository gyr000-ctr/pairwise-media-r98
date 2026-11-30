# imgautolevel

## 题面（可直接粘贴）

自动色阶（分位裁剪 + 通道独立）。约束：裁剪分位与解析式 ≤1e-9；映射单调不减且端点映射到 0/1（≤1e-12）；常量图映射后仍为常量（≤1e-12）；通道独立时不改变通道排序（可测）；100 万像素不超过 600 ms；非法分位可区分报错。 工作目录为仓库内的 imgautolevel/。 验收：cd imgautolevel && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgautolevel && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
