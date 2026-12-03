# cubemapfilter

## 题面（可直接粘贴）

立方体贴图滤波（粗糙度分层 + 面间无缝）。约束：必须按粗糙度分层预滤波并做面间边界采样，面边界处采样方向连续（相邻方向差 ≤1e-6，可测）；粗糙度 0 时必须退化为原图（≤1e-9）；粗糙度增大时方差单调下降（可测）；六面权重和为 1（≤1e-12）；1 万次采样不超过 700 ms；非法面索引与非法粗糙度可区分报错。 工作目录为仓库内的 cubemapfilter/。 验收：cd cubemapfilter && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd cubemapfilter && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
