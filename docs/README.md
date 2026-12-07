# 仓库导航

本仓库统一维护 W-Decision / Mind。主基座配置为 Qwen4-35B-A3B，
Qwen3.5-4B 用于训练流程测试，Qwen3.5-9B 可通过 `test-9b` 显式选择为候选；标注服务的模型独立配置。

| 目录 | 内容 |
| --- | --- |
| `scripts/` | 训练、数据、标注和验收入口及共享模块；远端任务按同一目录冻结源码快照 |
| `console/` | 本机标注控制台界面、静态资源和依赖许可证 |
| `docs/annotation/` | 标准 API 接入、控制台和知识图谱标注指南 |
| `docs/training/` | Colab 训练、检查点恢复及本地训练循环 |
| `requirements/` | 控制台、清洗、基准和源码检查的独立依赖 |
| `notebooks/` | 当前 Mind 4B 的本地与 Colab 入口 |
| `notebooks/legacy/` | 历史实验 Notebook，由同一生成器维护 |
| `benchmarks/` | 冻结的任务协议、Schema、分组与验收规则 |
| `third-party/` | 上游原始许可证；不含模型或数据集 |

## 常用入口

| 工作 | 入口 | 说明 |
| --- | --- | --- |
| 标注 API | `scripts/mind_provider.py` | [OpenAI / Anthropic 配置](annotation/standard-api.zh-CN.md) |
| 标注队列和控制台 | `scripts/mind_api.py`、`scripts/mind_console.py` | [操作指南](annotation/console.zh-CN.md) |
| 原始语料与分组 | `scripts/collect_mind_fineweb.py`、`scripts/prepare_mind_cohort.py` | 来源记录、去重、固定分区及证据准入 |
| 训练 | `scripts/train_mind.py`、`scripts/run_mind_colab.py` | [Colab 与恢复](training/colab.md) |
| 自动训练循环 | `scripts/mind_loop.py` | [本地循环](training/local-loop.md) |
| 源码检查与打包 | `scripts/check-source.py`、`scripts/package-release.py` | 发布范围由根目录 `PUBLIC_FILES.txt` 固定 |

实际语料、标签、任务状态、模型、检查点和凭据保存在仓库外。
教师模型生成并复核的标签属于 silver；人工 gold、冻结测试集和训练数据分别管理。
