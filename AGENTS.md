# AGENTS.md

- **项目名称** W Decision Model / Mind
- **技术栈** Python 3.12、Transformers/PEFT 决策与条件指针训练适配器、Jupyter Notebook、浏览器控制台，源码 CI 使用哈希锁定 Pillow
- **更新时间** 2026-12-08

## 1. 常用命令（验证基线）

- **安装依赖** 仅设置 CPU 合成验收环境。用 `python3.12 -m venv "$RUNNER_TEMP/cpu-checks"`，再用该环境的 `python -m pip install --only-binary=:all: --no-deps --require-hashes -r requirements/ci.txt`。
- **本地构建** `python3 -S scripts/package-release.py` 构建审核源码包。保持原工作流提供的精确源码身份，完成后从 `dist` 执行 `sha256sum --check --strict SHA256SUMS`。
- **运行全部测试** 用已配置 `requirements/ci.txt` 的 CPU 环境分别执行 `python scripts/check_governance_benchmark.py`、`python scripts/check_myworld.py`、`python scripts/check_tetris.py`。
- **运行单个测试** `python scripts/check_tetris.py`，在同一 CPU 合成验收环境执行。
- **类型与静态检查** `python3 scripts/check-source.py` 和 `python3 -m compileall -q scripts`。保留文件许可清单、原始历史扫描和 notebook 语法校验。

## 2. 架构与代码规范

### 目录约定

- **scripts/mind_models.py** 统一主基座 `Qwen/Qwen4-35B-A3B`、测试模型 `Qwen/Qwen3.5-4B` 和显式候选 `test-9b`（`Qwen/Qwen3.5-9B`）。默认 main；当前固定 Transformers 5.27.0 已包含 Qwen4 架构，但完整主基座 GPU 训练、恢复和重载尚未验收，main 在安装/训练前显式停止，不能据此声称训练迁移已完成。test 和 test-9b 需显式选择。兼容性证据与后续验收见 README；依赖已升级；主基座 GPU 验收仍待完成。
- **scripts/train_mind.py、scripts/mind_pointer.py、scripts/mind_data.py** 决策、条件指针和生成训练，固定 tokenizer、标注范围和分组边界。
- **scripts/mind_myworld.py、scripts/prepare_mind_cohort.py** 维护本地数据抽取、来源证据、分组划分和 cohort 样本精确覆盖。
- **scripts/mind_api.py、scripts/mind_api_remote.py、scripts/mind_console.py、console/** 有界标注队列、CPU SSH worker 和 loopback 控制台，检查预算及不确定结果恢复。
- **notebooks/、scripts/build_notebook.py** 受审 notebook 入口与生成器，修改时保持一致。
- **benchmarks/、third-party/** 审核过的基准定义、第三方原始许可及来源说明。
- **PUBLIC_FILES.txt、scripts/check-source.py、scripts/package-release.py** 固定发布范围与源码身份，构建并核对可审归档。

- 参照同类模块的错误处理、日志和接口约定。调整公共模块时检查所有调用方、契约和依赖。

## 3. 标准工作流

1. 阅读相关源码、锁文件、测试和原 CI。定位根因并确认影响范围。
2. 小范围明确问题直接修复。跨模块或涉及契约时先明确修改面和可验证的完成条件。
3. 保持最小改动，沿用项目的现有门禁。
4. 执行适用验证，检查工作树和实际运行证据，以所属项目的原始记录为准。

### 项目维护约定

- 改变数据、标注或返回契约时，核对控制台、SSH worker、CLI 与 notebook 调用方。保持来源身份、分组隔离、完整断言、成本保留和显式重试。
- 保留整个自有源码和原发布清单。依既有维护约束，文档与源码检查仅覆盖本地、CPU 合成输入，GPU、云任务、数据采集和外部 provider 均由另行授权的任务操作。
- 公开发布仅包含 PUBLIC_FILES.txt 指定源码；私有维护历史、配置、数据与运行产物不可推送到公开远端。模型质量和部署单独验收。

### 既有项目细则

#### W Decision Model public source

Keep the full owned Mind application together: training, conditional pointer,
grouped data and cohorts, prompt/annotation governance, scoring/calibration,
verification, the bounded annotation queue, CPU SSH worker and loopback console,
indexed graph/paper extraction, raw-data adapters and bounded local-loop executor.
Do not reduce this source to a pointer, script subset, console stub or old baseline.

Use the simplest direct change. Preserve existing entrypoints and all assertions,
source and tokenizer identities, split isolation, exact quotas and denominators,
budget/call reservations, explicit uncertain-result retry, checkpoint integrity,
backup cancellation/progress callbacks and saved reload checks. No unnecessary
tests or abstractions. Keep Python assertions enabled; optimized -O execution is
unsupported. The explicit offline schema catalog is a separate I/O boundary
and must not be replaced by assertion-only filtering. Keep notebook source consistent with its generator.

Do not install or execute the product, GPU stack or provider clients as part of
source editing. Do not train, download models/data, allocate compute, use Colab,
access GPU/DB/Drive, start production, call annotation APIs or change running jobs.
Explicitly authorized runtime tasks may use the maintained Colab trainer and
standard annotation APIs. Source editing and CPU verification alone do not
authorize starting or modifying runtime workloads. Keep runtime inputs private.

Console credentials stay in the controller's process memory, never the SSH worker,
source, queue metadata, logs or backup payload. Keep requests stateless and tasks
schema/version/instruction/content-aware. Unknown paid-call results retain their
cost reservations until an explicit operator decision; cache hits and model reviews
are not independent human adjudication. Do not launch a real batch or training while
estimating costs, checking source or demonstrating the UI.

No records, weights, adapters, corpora, teacher/provider outputs, actual queues,
cache, runs, metrics, inventories, credentials, env files or private history belong
in this distribution. Protected private plugins and unknown-rights assets stay
outside. Caller-owned model/data/provider permissions require separate review.
Use the documented example path families and caller-controlled configuration;
preserve strict path and host guards when changing an authorized deployment.

LICENSE covers the owned MIT application. The vendored original Clef source is
Apache-2.0; preserve its original license and provenance, plus the console dependency
originals/provenance. Do not restore the removed copyleft dependency paths. Code
licensing grants no model/data/provider-output rights. Update PUBLIC_FILES.txt for
intentional source-path changes. No private experiment history or artifacts may
enter the public checkout or release. Public publication must use a reviewed tree
and public-only ancestry. Do not dispatch workflows or replace shared runners
as a side effect of publishing source.

Source delivery preserves the existing source allowlist, privacy,
Python/notebook syntax and CPU-only synthetic governance, MyWorld and Tetris
checks. Only the hash-pinned Pillow CI dependency is installed for these checks.
No product, provider, GPU or real-data workflow is executed. Do not claim runtime, model quality, GPU,
real-data or production acceptance from source checks.

Owned/local tasks use local files and hashed snapshots only. Do not invoke
rclone/Drive or wait for cloud receipts for these tasks. Preserve existing legacy
archives. The console rejects the removed --drive option explicitly. This source
update does not authorize collection, annotation, inference or training.

##### Source verification and publication

Run the allowlist/syntax checks and the existing CPU checks above. Publication
must exclude private maintenance files; `check-source.py` accepts either the exact
public tree or the complete private maintenance checkout and checks frozen research
hashes in the latter. Public notebooks must contain no output or execution state.
Scan every public blob and the complete public commit history before pushing.
Use a generic organization commit identity; do not publish operator email addresses,
internal endpoints, credentials, experiment receipts or private commit ancestry.

Preserve existing tags and release assets. Packaging checks exact 0644/0755 file
modes, committed bytes and SOURCE_SHA identity. A source release does not qualify
model quality or deployment. See docs/publication.md for the publication boundary.

## 4. 质量红线（禁止事项）

- 保留原测试和断言，禁止跳过、弱化或硬编码以制造通过。禁止用忽略指令或空异常处理隐藏错误。
- 只改任务相关内容，保留已有未提交工作。未经授权不得添加第三方依赖、修改真实凭据或执行破坏性数据操作。

## 5. 升级与求助机制（何时停下问人）

- 需求歧义导致显著不同的方案，或涉及破坏公共契约时，先请维护者决定。同一错误在两次有依据的修复后仍存在，或缺关键依赖和授权时，记录精确恢复点。独立工作继续推进。

```text
NEED_DECISION
现状与问题: <冲突或阻断>
已排查事实: <具体文件、命令及结果>
备选方案:
- 方案 A（推荐）: <做法与影响>
- 方案 B: <做法与影响>
```

## 6. 交付摘要格式

- **改动原因与思路** 说明问题和实现范围。
- **改动文件清单** 列出文件及其变动。
- **验证结果** 写明实际命令与结果，关联精确 SHA 和 CI/发行证据。
- **遗留风险（如有）** 标出具体限制和恢复点。
