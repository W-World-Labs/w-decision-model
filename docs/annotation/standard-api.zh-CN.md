# 标准 API 数据标注

标注队列共用 `scripts/mind_provider.py`，支持 OpenAI Chat Completions 和
Anthropic Messages，包括流式输出。模型名由配置传入，不依赖特定网关。
任务仍经过原有 JSON Schema、证据、复核、缓存、调用次数和分区校验。

## 配置

| 环境变量 | 含义 |
| --- | --- |
| `MIND_API_PROTOCOL` | `openai`（默认）或 `anthropic` |
| `MIND_API_ENDPOINT` | API 基址；OpenAI 通常含 `/v1`，Anthropic 可含或不含 `/v1` |
| `MIND_API_MODEL` | 服务实际公布的模型名；默认 `Qwen4-35B-A3B-NVFP4` |
| `MIND_API_KEY` | 可选，启动时读入进程内存并从进程环境移除；也可在控制台输入 |
| `MIND_API_INPUT_USD_PER_MILLION` | 显式输入价格，美元 / 百万 token |
| `MIND_API_OUTPUT_USD_PER_MILLION` | 显式输出价格，美元 / 百万 token |
| `MIND_API_CACHED_USD_PER_MILLION` | 显式缓存读取价格，美元 / 百万 token |

OpenAI 还接受 `OPENAI_BASE_URL`、`OPENAI_API_KEY`；Anthropic 接受
`ANTHROPIC_BASE_URL`、`ANTHROPIC_AUTH_TOKEN`。`MIND_API_*` 配置优先。
三项价格需一起设置。自有本地服务可明确填 `0`；这只表示没有外部 API
账单，不代表算力免费。不提供价格时，OpenAI 仅在 `/models` 实际返回
`pricing` 时使用它；Anthropic 必须显式配置。未知价格不会被当作零费用。

HTTPS 可连接标准供应商。HTTP 仅接受明确的 `10.0.0.0/16` IP 直连入口，
这些请求不经过系统代理；该网段接受 `local` 一类非空占位凭据。
其他入口不接受短占位凭据。URL 不允许内嵌凭据、query 或 fragment，
客户端不跟随重定向。密钥不会复制给 CPU worker，也不进入任务或缓存。

下面的 `OPENAI_BASE_URL` 和 `MODEL_ID` 由操作者填写，启动参数见[控制台指南](console.zh-CN.md)：

```sh
export MIND_API_PROTOCOL=openai
export MIND_API_ENDPOINT="$OPENAI_BASE_URL"
export MIND_API_MODEL="$MODEL_ID"
export MIND_API_INPUT_USD_PER_MILLION=0
export MIND_API_OUTPUT_USD_PER_MILLION=0
export MIND_API_CACHED_USD_PER_MILLION=0
python scripts/mind_console.py --state /private/controller-state \
  --ssh-config /private/operator/ssh_config --host authorized-gpu \
  --remote-python /private/decision-runs/runtime/.venv/bin/python --read-key
```

Anthropic 使用 `MIND_API_PROTOCOL=anthropic` 和对应的基址。
占位凭据可在 `--read-key` 提示时输入，不需要写入文件。
修改模型、协议或服务地址后创建新任务，防止旧任务跨服务继续执行。

## 标注行为

OpenAI 使用 JSON 输出模式；Anthropic 在系统指令中明确要求原始 JSON。
两者返回的文本都必须通过相同的严格 JSON 与 Schema 校验；不会静默剥除
代码框、补字段或把解析失败当作成功。流式响应必须完整结束才可进入缓存。
服务超时或断流仍保留未确认请求状态，不自动重发。

请求保持无历史上下文，每条记录独立标注，再用独立请求复核。
协议、服务地址、模型、任务规范和输入共同参与请求身份。
支持的上下文上限不等于实际发送量：现有字节、输出 token 和调用次数上限
继续生效。图片、工具调用和业务动作不属于这个文本标注接口。

先用控制台的虚构任务验证连接、校验与导出，再选择已冻结的私有候选库。
虚构 JSON 导出明确为不可训练；真实 Mind 导出还需学生 tokenizer 与证据
准入校验。模型复核标签始终标记为 silver，不能充当独立人工 gold。
