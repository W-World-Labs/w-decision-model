const csrf = document.querySelector('meta[name="control-token"]').content;
const $ = (id) => document.getElementById(id);
const money = (n) => `$${Number(n || 0).toFixed(6)}`;
const names = {
  queued: "排队",
  running: "运行中",
  pausing: "正在暂停",
  paused: "已暂停",
  cancelling: "正在取消",
  cancelled: "已取消",
  complete: "已完成",
  failed: "失败待恢复",
  budget_exceeded: "达到预算上限",
  needs_review: "调用待核对",
};
const cards = new Map();
const reasonNames = {
  accepted: ["通过自动审校", "可用于本轮训练的银标", "accepted"],
  ambiguous_annotation: [
    "标注模型报告歧义",
    "原文可能有歧义，也可能是模型不确定；需要复核",
    "model",
  ],
  critic_rejected: [
    "复核模型不同意",
    "同模型的两个上下文存在判断分歧，尚不能判定谁对",
    "model",
  ],
  invalid_field_evidence: [
    "字段证据未通过规则",
    "输出没有满足逐字证据与唯一定位约束",
    "model",
  ],
  invalid_event_evidence: [
    "主事件证据未通过规则",
    "事件证据为空或不是原文中的连续文本",
    "model",
  ],
  student_unsupported_token_boundary: [
    "学生模型词元边界不兼容",
    "我们的指针头与分词粒度限制，不能据此认定语义错误",
    "local",
  ],
  annotation_schema: [
    "标注 JSON / schema 不合规",
    "API 已返回，输出未满足我们约定的格式",
    "model",
  ],
  critique_schema: ["复核格式不合规", "复核输出未满足约定格式", "model"],
  graph_unresolved_or_ambiguous_evidence: ["实体证据无法唯一定位", "引文未逐字出现或重复出现，需要原文上下文；属于标注与协议的匹配问题", "model"],
  graph_relation_reference_or_type: ["关系端点或类型不合规", "端点不存在、证据无效、自关系或关系类型超出规范；不代表 API 请求失败", "model"],
  graph_coreference_reference: ["共指成员证据或引用无效", "共指成员必须对应有有效原文证据的实体，且不能重复指向同一成员", "model"],
  graph_coreference_duplicate_or_overlap: ["共指分组重复或重叠", "一个实体被重复列出或进入多个共指组，未通过一致性规则", "model"],
  graph_entity_duplicate: ["实体重复抽取", "同一个原文位置与类型重复出现，保留拒收记录", "model"],
  graph_schema_limits: ["图谱超出格式容量", "实体、关系或证据长度超过本轮冻结上限", "local"],
  graph_index_evidence: ["证据块内引文未通过", "引文在指定原文块中缺失或不唯一；程序保留初稿与逐实体纠错结果", "model"],
  graph_index_reference: ["证据块引用无效", "块ID不存在或引用结构不符合冻结协议", "model"],
  graph_source_reserved_marker: ["原文含保留标记", "当前标记协议无法无歧义表示此原文，完整隔离留样", "local"],
  student_context_or_generation_budget: ["学生模型上下文容量不足", "完整原文与输出超过本轮容量；不会静默截断后用于训练", "local"],
  gateway_extraction_unconfirmed: ["标注调用结果未确认", "通道中断后未找到完整缓存，排除此条并保留费用预留，避免重复计费", "local"],
  gateway_critique_unconfirmed: ["审校调用结果未确认", "抽取已保存，审校响应未确认；排除此条且不自动重复计费", "local"],
  gateway_repair_unconfirmed: ["纠错调用结果未确认", "初稿已保存，纠错响应未确认；排除此条且不自动重复计费", "local"],
  extraction_token_limit: [
    "标注输出触及上限",
    "输出预算与模型生成长度需要调整",
    "local",
  ],
  critique_token_limit: [
    "复核输出触及上限",
    "输出预算与模型生成长度需要调整",
    "local",
  ],
};
const detailNames = {
  primary_event: "主事件",
  status: "状态",
  actor: "主体",
  date: "日期",
  place: "地点",
  WRONG_EVENT: "主事件选择",
  AMBIGUOUS: "存在歧义",
  WRONG_ACTOR: "主体判断",
  WRONG_DATE: "日期判断",
  WRONG_PLACE: "地点判断",
  WRONG_STATUS: "状态判断",
  OMITTED_FIELD: "遗漏字段",
  UNSUPPORTED_VALUE: "值缺少支持",
  INVALID_EVIDENCE: "证据问题",
  SCHEMA: "格式问题",
  empty: "值或证据为空",
  not_literal_source: "证据不是原文连续片段",
  value_not_unique_in_evidence: "值在证据中没有恰好出现一次",
};
const seconds = (n) => (n == null ? "—" : `${n.toFixed(2)} s`);
const rate = (n) => (n == null ? "待采样" : `${n.toFixed(1)} tok/s`);
let state = null,
  inFlight = false;
function setText(node, value) {
  const text = String(value ?? "");
  if (node.textContent !== text) node.textContent = text;
}
function notice(text) {
  setText($("notice"), text);
}
async function api(path, data) {
  const r = await fetch(path, {
    method: data === undefined ? "GET" : "POST",
    headers:
      data === undefined
        ? {}
        : { "Content-Type": "application/json", "X-Control-Token": csrf },
    body: data === undefined ? undefined : JSON.stringify(data),
    signal: AbortSignal.timeout(15000),
  });
  const value = await r.json();
  if (!r.ok) throw Error(value.error || `请求失败 ${r.status}`);
  return value;
}
async function action(path, data = {}) {
  try {
    await api(path, data);
    await refresh();
  } catch (e) {
    notice(e.message);
  }
}
function renderJob(job) {
  let card = cards.get(job.id);
  if (!card) {
    card = $("job-template").content.firstElementChild.cloneNode(true);
    cards.set(job.id, card);
    $("jobs").prepend(card);
    for (let i = 0; i < 4; i++)
      card
        .querySelector('[data-field="splits"]')
        .append(document.createElement("span"));
    card
      .querySelectorAll("[data-action]")
      .forEach((button) =>
        button.addEventListener("click", () =>
          action(`/api/jobs/${job.id}/${button.dataset.action}`),
        ),
      );
    card
      .querySelector("[data-quality-refresh]")
      .addEventListener("click", async (e) => {
        e.currentTarget.disabled = true;
        notice("正在读取私有主机上的结果，仅返回聚合统计。");
        try {
          await api(`/api/jobs/${job.id}/quality`, {});
          notice("详细分析已更新。");
          await refresh();
        } catch (error) {
          notice(error.message);
        } finally {
          card.querySelector("[data-quality-refresh]").disabled = false;
        }
      });
  }
  const field = (name) => card.querySelector(`[data-field="${name}"]`);
  setText(field("name"), job.name);
  setText(field("status"), names[job.status] || job.status);
  setText(field("message"), job.message);
  const concurrency = job.concurrency;
  setText(
    field("concurrency"),
    `${["running", "pausing", "cancelling"].includes(job.status) ? (concurrency?.current ?? job.config.workers) : 0} / ${concurrency?.peak ?? job.config.workers} · ${job.in_flight ?? 0}`,
  );
  const perf = job.performance || {};
  setText(
    field("latency"),
    `${seconds(perf.latency_p50)} / ${seconds(perf.latency_p95)}`,
  );
  setText(field("tps"), rate(perf.e2e_tps));
  setText(
    field("stream-tps"),
    perf.stream_samples && perf.stream_tps == null
      ? "块间隔过短 / 不适用"
      : rate(perf.stream_tps),
  );
  setText(
    field("ttft"),
    perf.stream_samples
      ? `${seconds(perf.ttft_p50)} / ${seconds(perf.ttft_p95)}`
      : "不可测 · 无流式样本",
  );
  setText(field("rps"), `${Number(perf.rps || 0).toFixed(2)} req/s`);
  setText(
    field("success"),
    job.calls
      ? `${((100 * (job.successful_requests || 0)) / job.calls).toFixed(1)}% · ${job.successful_requests || 0}/${job.calls}`
      : "待采样",
  );
  setText(
    field("metrics-note"),
    `延迟与 TPS：${perf.samples || 0} 个已完成网络响应样本，缓存命中不计入。端到端 TPS = 输出 tokens / 请求耗时；流式 TPS 估计首末内容块之间的速率，非服务端解码速率。TTFT 仅取 ${perf.stream_samples || 0} 个流式样本。请求速率为近 60 秒完成数，任务结束后为 0。`,
  );
  card.querySelector("[data-quality-refresh]").disabled = [
    "running",
    "queued",
    "pausing",
    "cancelling",
  ].includes(job.status);
  setText(
    field("mode"),
    job.response_mode === "stream" ? "流式" : "非流式 · 不计算TTFT",
  );
  const counter =
    job.config.selection_mode === "reviewed" ? job.reviewed : job.accepted;
  const target = Object.values(job.config.targets).reduce((a, b) => a + b, 0),
    accepted = Object.entries(counter).reduce(
      (a, [k, v]) => a + Math.min(v, job.config.targets[k]),
      0,
    );
  const progress = card.querySelector("progress");
  progress.max = target;
  progress.value = accepted;
  progress.id = `progress-${job.id}`;
  field("progress-label").htmlFor = progress.id;
  setText(
    field("progress-label"),
    `${job.config.selection_mode === "reviewed" ? "送审进度" : "通过配额"} ${accepted} / ${target}`,
  );
  ["train", "dev", "calibration", "test"].forEach((s, i) =>
    setText(
      field("splits").children[i],
      `${["训练", "开发", "校准", "测试"][i]} ${Math.min(counter[s], job.config.targets[s])}/${job.config.targets[s]}`,
    ),
  );
  setText(
    field("yield"),
    `${Object.values(job.reviewed).reduce((a, b) => a + b, 0)} / ${Object.values(job.accepted).reduce((a, b) => a + b, 0)}`,
  );
  setText(field("cache"), job.result_cache_hits);
  setText(field("calls"), job.calls);
  setText(
    field("tokens"),
    `${job.prompt_tokens.toLocaleString()} / ${job.completion_tokens.toLocaleString()}`,
  );
  setText(field("provider-cache"), job.provider_cached_tokens.toLocaleString());
  setText(field("cost"), money(job.spent_usd));
  setText(
    field("reserved"),
    `${money(job.reserved_usd)} · ${job.pending_calls || 0} 待结算 / ${job.uncertain_calls} 结果未确认`,
  );
  setText(field("reasons"), JSON.stringify(job.reasons, null, 2));
  renderQuality(job, card, field);
  renderWorkflow(job, field("workflow"));
  setText(
    field("export"),
    job.export
      ? job.export.trainable
        ? "Mind 四分区训练数据已验证，保留全部审校结果。"
        : "审校结果已导出，尚不可用于 Mind 训练。"
      : "",
  );
  setText(
    field("backup"),
    job.storage_policy === "local_only"
      ? `本地保存 · ${job.last_checkpoint_records || 0}条结果已建立快照 · 无网盘传输`
      : job.backup
      ? `历史Drive归档（已停止新上传）：${job.backup.remote} · ${(job.backup.bytes / 1e6).toFixed(2)} MB · SHA256 ${job.backup.sha256}`
      : job.checkpoints?.length
        ? `进度快照已验证：${job.checkpoints.length}份 · 最近${job.last_backup_records}条`
        : job.input_backup
          ? "冻结候选库已验证备份"
          : "",
  );
  card.querySelector('[data-action="pause"]').disabled = ![
    "running",
    "queued",
  ].includes(job.status);
  card.querySelector('[data-action="resume"]').disabled = ![
    "paused",
    "failed",
    "budget_exceeded",
    "needs_review",
  ].includes(job.status);
  card.querySelector('[data-action="cancel"]').disabled = [
    "complete",
    "cancelled",
    "cancelling",
  ].includes(job.status);
}
function renderWorkflow(job, node) {
  const current =
    job.stage === "complete"
      ? 4
      : ["freezing"].includes(job.stage)
        ? 2
        : job.stage === "backing_up"
          ? 3
          : ["annotating", "checkpoint_backup", "cooling"].includes(job.stage)
            ? 1
            : 0;
  const labels = [
    "冻结输入与本地快照",
    "标注与独立上下文复核",
    "数据冻结与准入",
    "本地校验与交付",
  ];
  const signature = `${job.stage}/${job.status}`;
  if (node.dataset.signature === signature) return;
  node.dataset.signature = signature;
  node.replaceChildren();
  labels.forEach((label, i) => {
    const li = document.createElement("li"),
      number = document.createElement("span"),
      text = document.createElement("span"),
      small = document.createElement("small");
    number.className = "step-number";
    number.textContent = i < current ? "✓" : String(i + 1).padStart(2, "0");
    text.textContent = label;
    small.textContent =
      i < current
        ? "已验证"
        : i === current
          ? ["paused", "failed", "needs_review", "budget_exceeded"].includes(
              job.status,
            )
            ? "等待处理"
            : "进行中"
          : "等待";
    li.className = i < current ? "done" : i === current ? "current" : "";
    if (i === current) li.setAttribute("aria-current", "step");
    li.append(number, text, small);
    node.append(li);
  });
}
function renderQuality(job, card, field) {
  const total = Object.values(job.reviewed).reduce((a, b) => a + b, 0);
  setText(
    field("service-health"),
    `API 服务层：${job.successful_requests || 0} 次响应成功 · ${job.rejected_requests || 0} 次已确认限流/过载拒绝 · ${job.in_flight || 0} 次在途 · ${job.uncertain_calls} 次结果未确认。下列拒收按 ${total} 条原文统计，不是 API 失败率。`,
  );
  const signature = JSON.stringify(job.reasons);
  if (field("reason-bars").dataset.signature !== signature) {
    const host = field("reason-bars");
    host.dataset.signature = signature;
    host.replaceChildren();
    for (const [key, count] of Object.entries(job.reasons).sort(
      (a, b) => b[1] - a[1],
    )) {
      const [label, description, category] = reasonNames[key] || [
        key,
        "需进一步检查的准入规则",
        "local",
      ];
      const row = document.createElement("div"),
        title = document.createElement("div"),
        name = document.createElement("span"),
        value = document.createElement("strong"),
        meter = document.createElement("meter"),
        note = document.createElement("small");
      row.className = `reason-row ${category}`;
      title.className = "reason-title";
      name.textContent = label;
      value.textContent = `${count} · ${((100 * count) / Math.max(1, total)).toFixed(1)}%`;
      title.append(name, value);
      meter.min = 0;
      meter.max = Math.max(1, total);
      meter.value = count;
      meter.setAttribute("aria-label", `${label}，${count} 条，共 ${total} 条`);
      note.textContent = description;
      row.append(title, meter, note);
      host.append(row);
    }
  }
  const report = job.quality;
  if (!report) {
    setText(
      field("quality-detail"),
      "详细分解尚未生成；运行中随本地快照更新，任务结束后可点击刷新。",
    );
    return;
  }
  const host = field("quality-detail");
  if (host.dataset.asof === String(report.asof)) return;
  host.dataset.asof = String(report.asof);
  host.replaceChildren();
  const stamp = document.createElement("p");
  stamp.className = "hint";
  stamp.textContent = `详细分析覆盖 ${report.reviewed} 条 · ${new Date(report.asof * 1000).toLocaleTimeString()}。多字段、多错误码可同时命中，分项之和可能大于记录数。`;
  host.append(stamp);
  for (const [key, title] of [
    ["graph_errors", "图谱校验命中项（可同时命中）"],
    ["repair_counts", "自动纠错结果"],
    ["ambiguous_fields", "歧义出现在哪些字段"],
    ["critic_codes", "复核模型为什么反对"],
    ["evidence_checks", "逐字证据规则命中项"],
    ["boundary_fields", "我们的分词边界限制"],
  ]) {
    const section = document.createElement("div"),
      heading = document.createElement("h5"),
      list = document.createElement("dl");
    heading.textContent = title;
    list.className = "detail-counts";
    for (const [code, count] of Object.entries(report[key] || {}).sort(
      (a, b) => b[1] - a[1],
    )) {
      const dt = document.createElement("dt"),
        dd = document.createElement("dd");
      dt.textContent = code
        .split(":")
        .map((c) => detailNames[c] || c)
        .join(" · ");
      dd.textContent = count;
      list.append(dt, dd);
    }
    if (!list.children.length) {
      const text = document.createElement("p");
      text.textContent = "无命中项";
      section.append(text);
    }
    section.prepend(heading);
    section.append(list);
    host.append(section);
  }
  if (report.boundary_examples?.length) {
    const details = document.createElement("details"),
      summary = document.createElement("summary"),
      list = document.createElement("ul");
    summary.textContent = "词元边界实例（仅长度，不展示业务文本）";
    for (const e of report.boundary_examples) {
      const li = document.createElement("li");
      li.textContent = `${detailNames[e.field] || e.field}：值长 ${e.value_chars} 字符；覆盖词元额外带入前 ${e.leading_chars}、后 ${e.trailing_chars} 字符。`;
      list.append(li);
    }
    details.append(summary, list);
    host.append(details);
  }
}
async function refresh() {
  if (inFlight) return;
  inFlight = true;
  try {
    state = await api("/api/state");
    renderLoop(state);
    renderExperiment(state.observed);
    $("empty").hidden = state.jobs.length > 0;
    for (const job of state.jobs.toReversed()) renderJob(job);
    applyVisibility();
    setText($("connection"), "已连接 · 本机控制台");
    setText($("updated"), `更新于 ${new Date().toLocaleTimeString()}`);
  } catch (e) {
    setText($("connection"), "连接中断，保留上次状态");
    notice(e.message);
  } finally {
    inFlight = false;
  }
}
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refresh();
});
refresh();
setInterval(() => {
  if (!document.hidden) refresh();
}, 2000);

function applyVisibility() {
  if (!state) return;
  const latest = (
    state.jobs.find((j) => j.status === "complete" && !j.config.demo) ||
    state.jobs.find((j) => j.status === "complete")
  )?.id;
  for (const job of state.jobs) {
    const terminal = ["complete", "cancelled"].includes(job.status);
    cards.get(job.id).hidden =
      !$("show-history").checked && terminal && job.id !== latest;
  }
}
$("show-history").addEventListener("change", applyVisibility);

let selectedStage = 2;
function renderLoop(snapshot) {
  const collection = snapshot.source_collection;
  $("source-collection").hidden = !collection;
  if (collection) {
    const progress = $("source-progress");
    progress.max = collection.target;
    if (Number.isFinite(collection.accepted)) progress.value = collection.accepted;
    else progress.removeAttribute("value");
    setText($("source-progress-label"), `FineWeb 原文候选 ${collection.accepted ?? "—"} / ${collection.target}`);
    setText($("source-summary"), `已扫描 ${collection.scanned.toLocaleString()} 条，保留 ${collection.domains.toLocaleString()} 个域名；按域名冻结训练 / 开发 / 校准 / 测试分区。候选尚非训练银标，审校通过后才进入训练。`);
  }
  const job = snapshot.jobs.find((j) => !j.config.demo);
  const reviewed = job
    ? Object.values(job.reviewed).reduce((a, b) => a + b, 0)
    : 0;
  const accepted = job
    ? Object.values(job.accepted).reduce((a, b) => a + b, 0)
    : 0;
  const ready = Boolean(job?.status === "complete" && job.export?.trainable);
  setText(
    $("overall-state"),
    ready ? "数据就绪 · 等待本轮训练" : "正在准备训练数据",
  );
  setText($("loop-status"), ready ? "数据阶段已完成" : "数据阶段进行中");
  setText(
    $("loop-description"),
    job
      ? `当前数据批次：${job.name}。训练与评测按同一数据版本关联，既有模型成绩单独展示。`
      : "等待后台提交新的数据批次。",
  );
  setText($("loop-reviewed"), reviewed.toLocaleString());
  setText($("loop-accepted"), accepted.toLocaleString());
  setText($("loop-next"), ready ? "原模型基线" : "标注与复核");
  setText(
    $("loop-backup"),
    state.training_loop?.storage_policy === "local_only" || job?.storage_policy === "local_only"
      ? "本地保存 · 无网盘传输"
      : job?.backup
      ? "本地文件 · 历史归档已校验"
      : job?.input_backup
        ? "原始输入已冻结"
        : "本地保存",
  );
  setText($("gate-title"), "本轮尚无可晋级模型");
  setText(
    $("gate-description"),
    "新数据的原模型基线、训练与独立评测尚未执行；本地数据冻结不代表模型已经达标。上一轮指针头仍需改进，不能自动晋级。",
  );
  const phases = [
    [
      "数据冻结",
      "来源与文档隔离",
      Boolean(job?.input_snapshot || job?.input_backup),
      "按文档组去重、排除旧评测关联，再按时间冻结独立分区。原始文本、图片与来源哈希保留在私有存储。",
    ],
    [
      "标注审校",
      `${accepted} 条可用银标`,
      ready,
      "源文标注、独立上下文复核、逐字证据和学生分词准入。拒收完整留样；所有自动标签均为银标。",
    ],
    [
      "原模型基线",
      "本轮待执行",
      false,
      "训练前在同一冻结开发/测试任务建立原始 BF16 模型基线。记录严格抽取、空字段误报、延迟与显存，禁止使用未训练头充当原模型成绩。",
    ],
    [
      "模型训练",
      "本轮待执行",
      false,
      "由后台选择模型与训练方案，绑定数据、代码与初始化权重版本。只使用训练集；中间检查点留存本地，可从已验证状态恢复。",
    ],
    [
      "独立评测",
      "本轮待执行",
      false,
      "开发集用于调整；封版后测试集仅验收，分别评估生成与指针头，报告覆盖率、格式错误、F1、完整记录准确率和成本。",
    ],
    [
      "质量门槛",
      "等待评测结果",
      false,
      "只有质量、资源与数据完整性都满足预先冻结的门槛才晋级。未达标进入错误分析；测试/校准目标不回流为下一轮训练样本。",
    ],
    [
      "版本与本地归档",
      "模型尚未生成",
      false,
      "冻结模型卡、配置、许可证、评测与完整文件清单；重新加载一致且本地哈希校验成功后才能交付。失败保留上一已验证版本。",
    ],
  ];
  const corpus = snapshot.cleaning_corpus;
  if (corpus) {
    const counts = corpus.counts;
    setText(
      $("corpus-summary"),
      `原数据池：新闻 ${corpus.news_documents} 条 + 论文 ${corpus.paper_documents} 篇，共 ${corpus.raw_documents} 份原文。结构核验通过 ${(counts["news:ready"] || 0) + (counts["arxiv:ready"] || 0)} 份，隔离待审 ${counts["arxiv:quarantine"] || 0} 份；原件完整保留。577 条事件银标另计，不作为清洗通过数。`,
    );
  }
  const training = snapshot.training_loop;
  $("training-runtime").hidden = !(training && training.job_id === job?.id);
  if (!training || training.job_id !== job?.id) setText($("loop-engine"), "等待本轮训练排程");
  let activeStage = ready ? 2 : (job?.input_snapshot || job?.input_backup) ? 1 : 0;
  if (training && training.job_id === job?.id) {
    const phaseNames = {
      waiting_annotation: "等待本地标注冻结",
      annotation_blocked: "数据门槛待处理",
      preparing: "核验数据",
      baselining: "原模型基线",
      training: "训练与开发评测",
      evaluating_dev: "开发集门槛",
      accepting_test: "独立测试验收",
      backing_up: "上传选定模型",
      complete: "闭环完成",
      retained_local: "权重保留本地",
      paused: "已暂停",
      waiting_gpu: "等待5090",
      failed: "失败待核对",
      cancelled: "已停止",
    };
    const finished = ["complete", "rejected", "failed", "cancelled"].includes(
      training.status,
    );
    activeStage =
      {
        waiting_annotation: 1,
        annotation_blocked: 1,
        preparing: 2,
        baselining: 2,
        training: 3,
        evaluating_dev: 3,
        accepting_test: 4,
        backing_up: 6,
        complete: 6,
        retained_local: 5,
      }[training.stage] ?? 3;
    setText($("overall-state"), phaseNames[training.stage] || training.stage);
    setText($("loop-status"), phaseNames[training.stage] || training.stage);
    setText(
      $("loop-next"),
      finished
        ? training.test?.passed
          ? "已完成验收"
          : "查看评测结果"
        : phaseNames[training.stage] || training.stage,
    );
    setText(
      $("loop-engine"),
      finished ? "本次有界迭代已结束" : "自迭代调度已连接",
    );
    setText(
      $("gate-title"),
      training.test
        ? training.test.passed
          ? "选定候选通过本轮门槛"
          : "未通过质量门槛，权重保留本地"
        : "等待独立评测结果",
    );
    setText(
      $("gate-description"),
      training.test
        ? `原模型 ${(training.test.original_f1 * 100).toFixed(2)}% · 训练后生成 ${(training.test.generation_f1 * 100).toFixed(2)}% · 指针头 ${(training.test.pointer_f1 * 100).toFixed(2)}%（严格F1）；${training.reload_verified ? "重载一致" : "重载待确认"}。`
        : training.max_rounds === 1
          ? "本轮固定一个训练方案；先冻结原模型基线，再训练和验收。测试与校准样本不用于训练或改参。"
          : "按开发集决定是否触发第二轮；选定一个候选后仅做一次测试验收。测试与校准样本不用于训练或改参。",
    );
    phases[2][2] = Boolean(training.baseline_complete);
    phases[2][1] = training.baseline_complete
      ? "基线已冻结"
      : training.stage === "baselining"
        ? "正在运行"
        : "等待";
    phases[3][2] = Boolean(training.selected_round);
    phases[3][1] = training.selected_round
      ? `已选第 ${training.selected_round} 轮`
      : `已完成 ${training.rounds?.length || 0} 轮`;
    phases[4][2] = Boolean(training.test);
    phases[4][1] = training.test ? "独立测试已完成" : "候选封版后执行";
    phases[5][2] = Boolean(training.test?.passed);
    phases[5][1] = training.test
      ? training.test.passed
        ? "通过本轮门槛"
        : "未达门槛"
      : "尚未验收";
    phases[6][2] = Boolean(training.local_records_complete || training.metadata_backup_verified);
    phases[6][1] = training.weights_uploaded
      ? "选定模型已备份"
      : finished
        ? "权重与记录留在本地"
        : "数据与记录保存在本地";
    $("training-runtime").hidden = false;
    const progress = training.progress || {},
      evaluation = progress.evaluation;
    const value = evaluation ? evaluation.done : progress.step,
      total = evaluation ? evaluation.total : training.requested_steps || 120;
    const bar = $("training-progress");
    bar.max = total;
    if (value != null) bar.value = value;
    else bar.removeAttribute("value");
    setText(
      $("training-phase"),
      (training.protocol_id?.startsWith("mind-knowledge-graph-") ? "知识图谱任务 · " : "旧事件任务 · ") +
        (phaseNames[training.stage] || training.stage),
    );
    setText(
      $("training-progress-label"),
      evaluation
        ? `${evaluation.name} · ${value}/${total}`
        : value != null
          ? `训练步数 ${value}/${total}`
          : finished
            ? "本次闭环已收尾"
            : "加载与准备中",
    );
    if (finished) {
      bar.max = 1;
      bar.value = 1;
      setText($("training-progress-label"), "本次闭环已收尾，实际步数与结果见记录");
    }
    const age = Date.now() / 1000 - (training.observed_at || training.updated);
    setText(
      $("training-freshness"),
      finished
        ? `已结束 · ${new Date((training.finished || training.updated) * 1000).toLocaleTimeString()}`
        : age > 20
          ? `状态延迟 ${Math.floor(age)} 秒`
          : `${Math.max(0, Math.floor(age))} 秒前更新`,
    );
    const telemetry = progress.gpu_telemetry_temperature_memory_MiB_utilization
      ?.split(",")
      .map((v) => v.trim());
    setText(
      $("training-telemetry"),
      `${telemetry ? `GPU ${telemetry[0]}°C · 显存 ${Number(telemetry[1]).toLocaleString()} MiB · 利用率 ${telemetry[2]}%` : "等待本阶段GPU采样"}${progress.logs?.loss != null ? ` · loss ${progress.logs.loss.toFixed(4)}` : ""} · ${training.storage_policy === "local_only" ? "本地执行 · 无网盘传输" : training.relay_alive ? "历史备份中继在线" : "本地保存"}`,
    );
    if (finished)
      setText(
        $("training-telemetry"),
        `本闭环 GPU 进程已结束 · ${training.local_records_complete ? "本地记录已完成" : training.metadata_backup_verified ? "历史记录归档已校验" : "本地记录待核验"} · 权重${training.weights_uploaded ? "已验证上传" : "留在本地"}`,
      );
    if (["waiting_annotation", "annotation_blocked"].includes(training.stage)) {
      bar.max = Object.values(job.config.targets).reduce((a, b) => a + b, 0);
      bar.value = reviewed;
      setText($("training-progress-label"), `标注审校 ${reviewed}/${bar.max} · 训练尚未开始`);
      setText($("training-telemetry"), "标注冻结、本地数据准入通过后才启动5090；当前未预留GPU。");
    }
    const rounds = $("training-rounds"),
      signature = JSON.stringify(training.rounds || []);
    if (rounds.dataset.signature !== signature) {
      rounds.dataset.signature = signature;
      rounds.replaceChildren();
      for (const r of training.rounds || []) {
        const dt = document.createElement("dt"),
          dd = document.createElement("dd");
        dt.textContent = `第 ${r.round} 轮 · 开发集`;
        dd.textContent = `生成F1 ${(r.dev.generation_f1 * 100).toFixed(2)}% / 指针 ${(r.dev.pointer_f1 * 100).toFixed(2)}% · ${r.dev.passed ? "达标" : "未达标"}`;
        rounds.append(dt, dd);
      }
    }
    for (const button of document.querySelectorAll("[data-loop-action]"))
      button.disabled =
        finished ||
        (button.dataset.loopAction === "resume"
          ? training.status !== "paused"
          : training.status === "paused" &&
            button.dataset.loopAction === "pause");
  }
  const host = $("training-loop");
  if (!host.children.length) {
    phases.forEach((phase, i) => {
      const li = document.createElement("li"),
        button = document.createElement("button"),
        number = document.createElement("span"),
        name = document.createElement("strong"),
        status = document.createElement("small");
      button.type = "button";
      number.className = "loop-number";
      name.textContent = phase[0];
      button.append(number, name, status);
      button.addEventListener("click", () => {
        selectedStage = i;
        renderLoop(state);
      });
      li.append(button);
      host.append(li);
    });
  }
  phases.forEach((phase, i) => {
    const li = host.children[i],
      button = li.firstElementChild;
    li.className = phase[2]
      ? "complete"
      : i === activeStage
        ? "next"
        : "pending";
    button.setAttribute("aria-pressed", String(i === selectedStage));
    setText(
      button.children[0],
      phase[2] ? "✓" : String(i + 1).padStart(2, "0"),
    );
    setText(button.children[2], phase[1]);
  });
  let detail = $("loop-stage-detail");
  if (!detail) {
    detail = document.createElement("p");
    detail.id = "loop-stage-detail";
    detail.className = "stage-detail";
    detail.setAttribute("role", "status");
    host.after(detail);
  }
  setText(detail, `${phases[selectedStage][0]} · ${phases[selectedStage][3]}`);
}
function renderExperiment(observed) {
  const host = $("experiment-results");
  if (!observed?.test) {
    setText($("observed-state"), "尚无既有实验");
    return;
  }
  setText(
    $("observed-state"),
    `${observed.steps || 0} 步 · 重载${observed.reload_verified ? "一致" : "待核验"}`,
  );
  const signature = JSON.stringify(observed.test);
  if (host.dataset.signature === signature) return;
  host.dataset.signature = signature;
  host.replaceChildren();
  for (const [key, label] of [
    ["original-test", "原模型生成"],
    ["trained-generation-test", "训练后生成"],
    ["trained-pointer-test", "训练后指针头"],
  ]) {
    const result = observed.test[key];
    if (!result) continue;
    const div = document.createElement("div"),
      small = document.createElement("small"),
      strong = document.createElement("strong"),
      caption = document.createElement("span"),
      meter = document.createElement("meter");
    small.textContent = label;
    strong.textContent = `${(result.span_f1 * 100).toFixed(2)}%`;
    caption.textContent = "严格抽取 F1";
    meter.min = 0;
    meter.max = 1;
    meter.value = result.span_f1;
    meter.setAttribute(
      "aria-label",
      `${label}，严格抽取F1 ${(result.span_f1 * 100).toFixed(2)}%`,
    );
    div.append(small, strong, caption, meter);
    host.append(div);
  }
  setText(
    $("observed-metrics"),
    "上一轮生成表现提升，指针头仍落后；样本规模较小，自动银标存在相关误差。成绩用于实验诊断，尚不代表生产可用。",
  );
}

for (const button of document.querySelectorAll("[data-loop-action]"))
  button.addEventListener("click", () =>
    action(`/api/training-loop/${button.dataset.loopAction}`),
  );
