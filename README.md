# Neovrix · Quant IV 与 N30

提供两个可独立运行的研究组件。Quant IV 为 Numerai Classic v6 生成横截面预测。N30 研究四选一问题中哪些专家计算可以安全跳过。两者各自评测，语言推理实验没有用于生成比赛排名。

## 本地演练

建议使用 Python 3.11 和独立虚拟环境。在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python test_release.py
python smoke.py
```

测试覆盖路由的临界值、五条专家路径、预测文件格式、时间边界及历史标签延迟。演练在系统临时目录内生成模拟数据，训练四个量化阶段并输出 128 行离线预测，结束时清理临时文件。演练无需账号、真实数据和预训练权重。合成数据上的数值仅用于验证流程。

## Quant IV

模型融合岭回归、神经网络与 LightGBM，使用 20 日和 60 日目标，按周做部分特征中性化。最近 78 个符合条件的历史截面用于调整组合，反馈日期必须早于预测日超过 112 个自然日。训练结束后的历史表是静态快照，后续预测不会自动补入新标签。目标、特征或数据分布变化时请在新目录重训。

1. 通过 [Numerai 官方入口](https://docs.numer.ai/) 取得同一轮 Classic v6.0 数据。自行遵守数据使用条件。
2. 设置环境变量 `NEOVRIX_SNAPSHOT` 为训练轮次整数。默认值为 1420，仅用于复现原实验。把 `features.json`、`train.parquet`、`validation.parquet`、`live.parquet` 和 `live_example_preds.csv` 放入 `private/data/numerai8/<轮次>/`。可通过 `NEOVRIX_HOME` 更换 private 根目录。
3. 执行 `python train.py`。真实快照计算量较大，使用 CPU 训练。已有基线时程序拒绝覆盖。只使用自己生成、来源可信的模型文件。
4. 保持相同的环境变量，执行 `python compete.py`。程序读取当前轮次，按需下载公开 live 数据，验证股票顺序、目标、日期、数值范围、唯一性和窗口，在 private 下的 ready 目录写出 CSV 和 JSON 检查记录。
5. 依照 [官方提交说明](https://docs.numer.ai/numerai-tournament/submissions/) 在对应轮次提交，留意实际截止时间与平台回执。程序不会登录、上传预测或质押。

| 命令 | 输出含义 |
|---|---|
| `python compete.py` | 只为已确认的常规窗口导出 REGULAR 文件 |
| `python compete.py --allow-late` | 可生成 LATE_CHECK_WEBSITE 文件，需在官网确认该轮仍可迟交 |
| `python compete.py --replay 1424 20261218` | 使用已有的对应轮次数据离线验证，标记 OFFLINE_ONLY |

本地 Quant IV 在 2024 年 1 月至 2026 年 9 月的 141 周历史区间，周均 CORR 为 0.0174303。该区间被重复使用，不能据此推算未来表现、官方排名或收益。原项目训练权重、本地数据、预测和个人账户信息不包含在仓库中。

## N30 路由

[原理和实验](RESEARCH.md) · [实现](router.py) · [可运行测试](test_release.py)

N30 的输入是已有模型对四个选项的分数和投票。语义与检索模块通过回调提供证据。对确定不会改变首选项的问题，程序在执行专家之前退出。其余问题继续交给可学习的递归控制器。

公开范围包括路由组件、五路径重放、独立训练的量化代码和合成测试。完整语言模型、语料库、训练过的语言权重与 FinEval 题目不在此仓库。公开测试可以验证算法性质，原项目上的分数需要对应模型及数据才能复现。

## 发布范围

本仓库供研究审阅。未附加开源授权条款。未包含任何交易或自动提交功能。
