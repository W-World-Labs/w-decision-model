# Mind 标注控制台

这是完整的自有本机应用：Flask 控制器与持久队列、经授权的 CPU SSH
存储/校验 worker，以及随源提供的 HTML/CSS/JavaScript 界面。训练循环由单独显式启动并授权的有界 executor 执行。
源码不含真实记录、状态、缓存、标注、供应商输出、模型或凭据；模型审查标签是
silver，不是独立人工裁定的 gold。

## 配置与用户显式操作

源码审查没有执行下面的命令。控制台依赖与 GPU 训练环境分开，精确版本及原许可
见 console/licenses/INDEX.md。用户自行供应经授权的 Python 环境、SSH
配置和主机；checkout 不会安装或运行产品。

CPU worker 使用独立的 `requirements/annotation.txt`，包含 JSON Schema、Jinja2
及与训练环境一致的 Transformers/tokenizers。仅安装 tokenizer 依赖不能保证
`apply_chat_template` 可用；真实准入会渲染学生模型的聊天模板。
worker 不需要加载模型权重或使用 GPU。SSH 源码快照包含 `mind_models.py`，
用于选择同一模型的 tokenizer 目录。

严格示例路径必须在控制器、worker、备份 helper 中一致：
`/private/decision-data/` 存候选库、缓存与快照，`/private/decision-runs/`
存隔离源码、运行和 worker Python，`/private/models/` 存用户自行供应的原模型。
它们不是实际基础设施清单。若改部署路径，应同时修改匹配白名单，保留父路径、
符号链接、身份和完整性守卫。示例 SSH 主机为 `authorized-gpu`。
本地任务使用本地 hash 快照；凭据只留控制工作站，不进入源仓或 worker。

通过环境变量配置标准 OpenAI / Anthropic 服务、模型和价格，见
[标准 API 接入](standard-api.zh-CN.md)。HTTPS 为默认要求；明确的
`10.0.0.0/16` 直连入口支持 HTTP 与非空占位凭据。
```sh
MIND_API_ENDPOINT=https://gateway.example.invalid/v1 python scripts/mind_console.py \
  --state /private/controller-state \
  --ssh-config /private/operator/ssh_config \
  --host authorized-gpu \
  --remote-python /private/decision-runs/runtime/.venv/bin/python \
  --port 18765
```

服务仅绑定 `127.0.0.1`，限制 trusted hosts、同源 POST 和控制 token，关闭
调试与 reloader。`--read-key` 无回显读取密钥；也可在界面设置/清除。密钥仅驻进程
内存，不发送给 SSH worker，也不写任务元数据；活动任务须先暂停并等待当前请求
收尾，才能更换凭据。公开代理、隧道或对外监听需要另行安全审查。

`--observed-run /private/observed-run` 只读取已有 aggregate status/training/
summary 供观察，不启动训练，不携带实际运行文件，也不代表训练或数据质量验收。

## 完整操作链

1. 用原 preparation/cohort 工具准备冻结候选库，保 source/manifest/checksum、
   历史组排除与时间/分组 split。真实输入、标签及生成结果始终私有。
2. 选固定 Mind 规范或带 id/version/instruction/schema 的自定义 JSON 任务。
   任务与内容共同参与身份/cache key；请求无历史，不继承其他记录的上下文。
3. 配置 split 定额、预算、并发、token/context/调用上限、缓存 TTL/容量与
   备份频率。保留 Mind 最小导出定额、tokenizer/证据准入断言；小虚构检查
   是独立 JSON 模式，不是训练数据质量证据。
4. 付费前冻结并备份输入；worker 校验 source/code/tokenizer 身份、hash、
   文档组及 split 隔离，保留拒绝原因、失败与全部覆盖分母。
5. 界面完整显示队列、进度、指标、定额、供应商缓存 token、已花费和最坏预留。
   自定义 JSON 结果明确不可作为 Mind 可训练导出。
6. 使用暂停、继续、取消；重启后未完成任务进入 paused。未知付费结果保留费用
   预留，须显式确认再重试，不能用缓存或重启来静默重复计费。
7. 输入、进度、最终不可变快照均保留在经授权的本地 worker，保留 hash、
   原文边界和失败证据。本地完成不代表已获网盘回执。
8. 完成历史、JSON 与 Mind 导出分开查看；标注和只读状态不启动训练、改冻结测试集，
   也不会把模型复核自动变成人工 gold。循环控制需要单独授权并启动的 executor。

缓存支持 stats、按 TTL/容量 prune、按 namespace 显式 clear；管理前需暂停
活动任务。原表单、预设、原生校验、历史、刷新及取消/不确定重试流程完整保留。

GET 路由为 `/`、`/api/state`；POST 路由为 `/api/credential`、
`/api/credential/clear`、`/api/jobs`、`/api/jobs/<id>/<action>` 和
`/api/cache/<action>`。状态变更保控制 token，浏览器沿用同源 JSON 请求。
不得记录请求正文、源记录、供应商响应正文或凭据。

迁入源代码原有的两条路由如下；不是本次另行设计的外部服务：

| 方法与路径 | 请求与结果 | 归属与边界 |
| --- | --- | --- |
| `POST /api/jobs/<id>/quality` | JSON `{}` 返回 CPU worker 的质量报告；未知任务为 404，任务须处于 complete/paused/failed/cancelled。 | 本地控制器拥有所选任务，不执行模型推理。 |
| `POST /api/training-loop/<action>` | action 仅为 pause/resume/cancel；JSON `{}` 返回 `{"requested":"<action>"}`。 | 仅向现有且另行授权的 executor 写入请求，不启动 executor。 |

全部 POST 仍统一要求 Origin/控制 token；表单请求重定向到 `/`，JSON 请求返回
JSON。原有方法和路径不变。当前任务状态中的 `storage_policy=local_only` 和
`local_checkpoints` 表示本地快照，不表示网盘校验回执；这些 loopback 运维入口
不授予远程、租户或生产部署权限。

## 当前边界

标准 API 接入已使用用户授权的本地 Qwen 服务和虚构记录验证 OpenAI / Anthropic
的流式、非流式标注及复核。队列、Schema、缓存、预算和导出链路使用真实
CPU worker 逻辑与本机临时存储夹具验证；该检查不覆盖 SSH 部署。
真实候选库、学生 tokenizer 准入、人工质量和生产部署需各自的运行证据。

自定义 Schema 的 `$ref`、`$dynamicRef` 仅允许本地片段，并使用不取回外部
资源的 jschon 离线 Catalog。jschon 离线 Catalog 边界独立于 Python assert；其余任务、路径、预算
断言仍须启用，应用不支持 `-O`。私有运行记录和标注结果不进入公开仓库。

## 新版实现与本地存储

源码保留图谱/论文索引证据 schema、严格 JSON 解析、一次有界修复和独立复核、
背压控制、缓存重验证及本地检查点。缓存和新响应两条自定义 JSON 校验路径均使用
不取回外部资源的 jschon 离线 Catalog；HTTP 原有路由和 Origin/CSRF 约束不变。
旧 `--drive` 参数会明确报错，请从启动命令中移除；本地任务不启动 rclone/Drive，
也不等待云回执。历史独立备份工具仍保留源码，但控制台不会调用它们。
新增采集/benchmark 依赖声明与模型、数据权利仍须单独验收，未安装或运行。
