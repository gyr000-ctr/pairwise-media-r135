# brdfpreint

## 题面（可直接粘贴）

BRDF 预积分（重要性采样 + 查找表）。约束：必须用重要性采样预积分并生成二维查找表，查表值与逐样本暴力积分 ≤1%; 表必须单调：粗糙度增大时 A 分量单调不增（可测）；粗糙度 0 时 B 分量必须接近 1（≤0.01）；采样数增加时误差单调下降（可测）；1 万次查表不超过 600 ms；非法表尺寸与非法采样数可区分报错。 工作目录为仓库内的 brdfpreint/。 验收：cd brdfpreint && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd brdfpreint && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
