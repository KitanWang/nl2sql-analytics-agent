# 同一条 SQL 换一批订单，还能算对吗？

2026-12-15 在本地重新生成三批订单，逐题执行 [5 组存档预测](preds/)，用 pandas 重算参考答案。每组都是相同的 50 道中文题。表格统计通过题数，分母均为 50。结果只衡量查询结果与参考值是否一致。没有重新请求模型，也没有对历史自然语言解读评分。

| 历史配置 | 原始数据 20251018 | 20251019 | 20251020 | 合计通过 / 150 |
| --- | ---: | ---: | ---: | ---: |
| baseline，基础表结构 | 6 | 6 | 5 | 17 |
| schema，中文表列说明 | 23 | 24 | 22 | 69 |
| glossary，增加业务词表 | 46 | 46 | 45 | 137 |
| fewshot，再检索示例 | 49 | 49 | 47 | 145 |
| full，历史调用允许修复和解读 | 49 | 49 | 47 | 145 |
| full，执行前增加商品金额改写 | 50 | 50 | 48 | **148** |

每个配置有 150 个题目与数据组合。三个种子只改变模拟订单等数据，脏数据注入仍用默认种子 7。清洗后订单数分别为 8,927、8,908、8,842。每组预测都经过相同的改写检查，只有 full 的 E03 发生改写。缺少最终 SQL、校验失败或执行失败均计为未通过。[逐题记录](replay.json)包含输入文件指纹、通过标志、改写 SQL 和未通过题目的对照数据。

## 为什么重新判分

[历史报告](RESULTS.md)按题目允许 0.5% 至 2% 相对误差。原始数据上 schema 组按旧口径通过 47 题，按指标精度只通过 23 题。以 A02 为例，历史 SQL 只加总明细，得到 16,990,440.81 元。订单销售额还要加运费、减整单优惠，参考值为 16,973,131.56 元。两者相差 17,309.25 元，约 0.102%，旧口径仍判为通过。

[新判分](../src/nl2sql/eval/precision.py)要求计数精确一致，金额按分、八道比率题按四位小数比较。对查询值按 ROUND_HALF_UP 取指定精度，参考值沿用 pandas 题库。标量只取唯一一行的首列，G04 允许聚合返回 NULL 或零。分组题要求行数相等、所有行选择相同的一对键列和指标列。需排序的题逐行比较，其他题按含重复次数的集合比较。多余列不扣分。因此即使 SQL 正确，把客单价放在第三列的 B03 也可能未通过。

## 为什么第一名变了

E03 问销售额最高的五个商品。历史查询按商品分组，却对每条明细加了一次整单金额。原始数据中，错误查询把 Keyence 线扫相机 E745 排到首位，金额为 12,917,378.67 元。按明细重算后第一名是 Kistler 面阵相机 X659，金额为 8,791,317.18 元。两笔数属于不同商品，不能相减当作损失。

[改写规则](../src/nl2sql/semantics/grain.py)检查中文问题、分组列、连接键和聚合表达式，把符合条件的 `SUM(f.order_amount)` 改为对明细 `item_amount` 求和，再走一遍只读校验。涉及净额、分摊、复杂表达式等情形不自动改写。规则根据已知错例设计，新增的三次通过都来自 E03。第三批中第一名未变，金额从 17,052,656.59 元改为 11,898,593.51 元。

第三批数据的 E06 在第五名遇到两家同为 55 单的客户。SQL 用客户名作次排序键，参考名单选了另一家。F01 的汽车零部件和新能源退款率都显示为 0.0057，参考答案先排序后舍入，SQL 先舍入后排序。两题按原规则保留为未通过。并列时应先约定次排序键以及是否保留所有并列项。

## 如何复核

使用 Python 3.14.6、DuckDB 2.0.1、pandas 3.1.2 和 sqlglot 30.40.0。以下命令适用于 PowerShell。回放在临时目录建库，在 `outputs/replay.json` 写入新结果。可用 `strict_before` 和 `strict_after` 核对上表，`before` 和 `after` 保留相对容差判分。无次排序键的 SQL 可能在并列时返回不同顺序。

```powershell
$env:UV_PROJECT_ENVIRONMENT = "venv"
uv sync --frozen --extra dev --python 3.14.6
uv run --frozen --extra dev python scripts/replay.py
uv run --frozen --extra dev python -m pytest
```

历史 fewshot 和 full 均检索到与 A02 完全相同的问题。删除 A02 后，full 在改写前后分别通过 142/147 和 145/147，仍可能存在相似问法。新的在线评测会过滤同文示例，无法改变已经存档的 SQL。这些结果适合做回归检查，不能推断新问题、新表结构或线上用户的正确率。

## English summary

The offline audit replays five sets of archived SQL on three synthetic warehouses. Each has the same 50 questions and freshly computed pandas references. Counts must match exactly. Currency and ratios use two and four decimal places respectively. The full configuration matched 145 of 150 question–dataset pairs before the merchandise aggregation change and 148 after it. All three gains came from the same known product ranking case. Two ties still fail the reference comparison. One question appeared verbatim in retrieved examples. These numbers measure regression behavior on fixed SQL only. No model calls or narrative scoring took place.
