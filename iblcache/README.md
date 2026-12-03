# iblcache

## 题面（可直接粘贴）

IBL 缓存（探针分层 + 增量更新 + 版本号）。约束：必须按探针层级缓存并维护版本号，版本变化只使受影响层失效（失效层数少于总层数，可测）；缓存命中结果与重算一致（≤1e-9）；层级更新必须自底向上传播（父层版本 ≥ 子层版本，可测）；清空后版本归零；1 万次更新不超过 600 ms；非法层号与非法探针可区分报错。 工作目录为仓库内的 iblcache/。 验收：cd iblcache && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd iblcache && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
