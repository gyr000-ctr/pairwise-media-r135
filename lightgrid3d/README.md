# lightgrid3d

## 题面（可直接粘贴）

三维光照格（体素插入 + 逐格累加 + 边界延拓）。约束：必须把光源按 AABB 插入覆盖的体素格并累加，逐格结果与逐光源暴力累加 ≤1e-9；边界格必须按复制延拓而非丢弃（逐格可测）；空体素查询必须返回 0（≤1e-12）；格尺寸变化不改变总能量（≤1%）；1 万格 × 100 光源不超过 700 ms；非法格尺寸与非法光源盒可区分报错。 工作目录为仓库内的 lightgrid3d/。 验收：cd lightgrid3d && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd lightgrid3d && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
