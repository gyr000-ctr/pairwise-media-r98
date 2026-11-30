# imglocaltone

## 题面（可直接粘贴）

局部色调映射（边缘保持滤波 + 细节补偿）。约束：基底层由边缘保持滤波得到，细节=原图-基底（≤1e-12）；补偿后梯度符号保持不变（≤1e-12）且局部对比度提升可测；强度 0 恒等（≤1e-12）；光晕度量低于给定阈值；100 万像素不超过 900 ms；非法强度可区分报错。 工作目录为仓库内的 imglocaltone/。 验收：cd imglocaltone && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imglocaltone && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
