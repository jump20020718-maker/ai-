const bootstrap = JSON.parse(document.getElementById("bootstrap-data")?.textContent || "{}");

const state = {
  sessionId: `S-${Math.random().toString(16).slice(2, 10)}`,
  currentView: "overview",
  apiKey: localStorage.getItem("ai_cs_api_key") || "",
  model: localStorage.getItem("ai_cs_model") || bootstrap.default_model || "glm-4-flash",
  backend: localStorage.getItem("ai_cs_backend") || bootstrap.default_backend || "zhipu",
  baseUrl: localStorage.getItem("ai_cs_base_url") || bootstrap.default_base_url || "",
  lastTrace: {},
  evidenceFiles: [],
  chatFiles: [],
};

if (state.backend === "zhipu" && (state.baseUrl || state.model.includes("/"))) {
  state.backend = "openai-compatible";
}

const pageTitleMap = {
  overview: "总览",
  conversation: "客户会话",
  evidence: "售后取证",
  handoff: "人工接管",
  operations: "运营控制台",
};

const navList = document.getElementById("navList");
const pageTitle = document.getElementById("pageTitle");
const welcomeText = document.getElementById("welcomeText");
const heroStats = document.getElementById("heroStats");
const overviewCards = document.getElementById("overviewCards");
const promptChips = document.getElementById("promptChips");
const modelStateCard = document.getElementById("modelStateCard");
const chatLog = document.getElementById("chatLog");
const scenePill = document.getElementById("scenePill");
const handoffChip = document.getElementById("handoffChip");
const factsList = document.getElementById("factsList");
const missingList = document.getElementById("missingList");
const actionsList = document.getElementById("actionsList");
const queueList = document.getElementById("queueList");
const docStatusList = document.getElementById("docStatusList");
const topicList = document.getElementById("topicList");
const sceneSeries = document.getElementById("sceneSeries");
const chatForm = document.getElementById("chatForm");
const userInput = document.getElementById("userInput");
const chatFiles = document.getElementById("chatFiles");
const chatFileStrip = document.getElementById("chatFileStrip");
const evidenceForm = document.getElementById("evidenceForm");
const evidenceFiles = document.getElementById("evidenceFiles");
const evidenceList = document.getElementById("evidenceList");
const uploadState = document.getElementById("uploadState");
const sessionIdField = document.getElementById("sessionIdField");
const traceDrawer = document.getElementById("traceDrawer");
const tracePlanner = document.getElementById("tracePlanner");
const traceSlots = document.getElementById("traceSlots");
const traceCitations = document.getElementById("traceCitations");
const traceTools = document.getElementById("traceTools");
const traceSummary = document.getElementById("traceSummary");
const settingsModal = document.getElementById("settingsModal");
const backendInput = document.getElementById("backendInput");
const apiKeyInput = document.getElementById("apiKeyInput");
const modelInput = document.getElementById("modelInput");
const baseUrlInput = document.getElementById("baseUrlInput");

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function pretty(value) {
  return JSON.stringify(value ?? {}, null, 2);
}

function inferBackend(model, currentBackend, baseUrl) {
  const normalizedModel = (model || "").trim();
  if (currentBackend === "zhipu" && (baseUrl || normalizedModel.includes("/"))) {
    return "openai-compatible";
  }
  return currentBackend || "zhipu";
}

function renderModelState() {
  if (!state.apiKey) {
    modelStateCard.innerHTML = `<strong>模型未配置</strong><p>当前没有 API Key。你可以先浏览页面，但聊天不会进入大模型链路。</p>`;
    return;
  }
  const providerText =
    state.backend === "openai-compatible"
      ? `OpenAI-compatible · ${escapeHtml(state.baseUrl || "缺少 Base URL")}`
      : "智谱 Zhipu";
  modelStateCard.innerHTML = `<strong>模型已接入</strong><p>当前使用 <b>${escapeHtml(state.model)}</b><br>${providerText}</p>`;
}

backendInput?.addEventListener("change", () => {
  if (backendInput.value === "zhipu") {
    baseUrlInput.value = "";
  }
});

function switchView(view) {
  state.currentView = view;
  document.querySelectorAll(".view").forEach((node) => node.classList.toggle("active", node.dataset.view === view));
  document.querySelectorAll(".nav-item").forEach((node) => node.classList.toggle("active", node.dataset.view === view));
  pageTitle.textContent = pageTitleMap[view] || "总览";
}

function renderStats(summary = {}) {
  const cards = [
    { label: "SKU", value: summary.products ?? 0 },
    { label: "知识文档", value: summary.knowledge_docs ?? 0 },
    { label: "文档切片", value: summary.doc_chunks ?? 0 },
    { label: "评测样例", value: summary.eval_cases ?? 0 },
  ];
  heroStats.innerHTML = cards
    .map((card) => `<div class="stat-card"><strong>${escapeHtml(card.label)}</strong><span>当前种子底座</span><p>${escapeHtml(card.value)}</p></div>`)
    .join("");
}

function renderPromptChips(prompts = []) {
  promptChips.innerHTML = "";
  prompts.forEach((prompt) => {
    const button = document.createElement("button");
    button.className = "chip-button";
    button.type = "button";
    button.textContent = prompt;
    button.addEventListener("click", () => {
      switchView("conversation");
      userInput.value = prompt;
      userInput.focus();
    });
    promptChips.appendChild(button);
  });
}

function renderOverview(overview = {}) {
  overviewCards.innerHTML = (overview.cards || [])
    .map((card) => `<div class="stat-card"><strong>${escapeHtml(card.label)}</strong><span>实时概览</span><p>${escapeHtml(card.value)}</p></div>`)
    .join("");

  const queue = overview.handoff_queue || [];
  queueList.innerHTML = queue.length
    ? queue
        .map(
          (item) => `
            <div class="queue-item">
              <strong>${escapeHtml(item.queue_id)} · ${escapeHtml(item.scene)}</strong>
              <p>${escapeHtml(item.reason)}</p>
            </div>
          `
        )
        .join("")
    : `<div class="stack-item"><strong>当前人工队列为空</strong><p>高风险会话进入人工后会出现在这里。</p></div>`;

  docStatusList.innerHTML = (overview.doc_status?.status_breakdown || [])
    .map((item) => `<div class="stack-item"><strong>${escapeHtml(item.status)}</strong><p>${item.count} 条</p></div>`)
    .join("");

  topicList.innerHTML = (overview.eval_topics || [])
    .map((item) => `<div class="stack-item"><strong>${escapeHtml(item.topic)}</strong><p>${item.count} 条评测样例</p></div>`)
    .join("");

  const scenes = overview.scene_series || [];
  if (!scenes.length) {
    sceneSeries.innerHTML = `<div class="stack-item"><strong>还没有实时分布</strong><p>开始会话后，这里会显示场景占比。</p></div>`;
    return;
  }
  const max = Math.max(...scenes.map((item) => item.count), 1);
  sceneSeries.innerHTML = scenes
    .map(
      (item) => `
        <div class="chart-row">
          <strong>${escapeHtml(item.scene)}</strong>
          <span>${item.count}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${(item.count / max) * 100}%"></div></div>
        </div>
      `
    )
    .join("");
}

function renderStackList(target, items, emptyText, formatter) {
  if (!items || !items.length) {
    target.innerHTML = `<div class="stack-item"><p>${escapeHtml(emptyText)}</p></div>`;
    return;
  }
  target.innerHTML = items.map(formatter).join("");
}

function renderSummary(response = {}) {
  scenePill.textContent = response.scene?.label || "等待提问";
  handoffChip.textContent = response.handoff?.needed ? `已转人工 · ${response.handoff.reason}` : "未转人工";
  handoffChip.style.background = response.handoff?.needed ? "rgba(244, 209, 207, 0.8)" : "rgba(255,255,255,0.84)";

  renderStackList(
    factsList,
    response.facts || [],
    "当前还没有可直接引用的事实。",
    (fact) => `<div class="stack-item"><strong>${escapeHtml(fact.label)}</strong><p>${escapeHtml(fact.value)}</p></div>`
  );

  renderStackList(
    missingList,
    response.missing_slots || [],
    "本轮没有必须补齐的槽位。",
    (slot) => `<div class="stack-item"><strong>${escapeHtml(slot.label)}</strong><p>${escapeHtml(slot.prompt)}</p></div>`
  );

  renderStackList(
    actionsList,
    (response.actions || []).map((item) => ({ label: item })),
    "当前没有额外建议动作。",
    (item) => `<button class="chip-button action-chip" data-action="${escapeHtml(item.label)}" type="button">${escapeHtml(item.label)}</button>`
  );
}

function renderTrace(trace = {}) {
  state.lastTrace = trace;
  tracePlanner.textContent = pretty(trace.planner || {});
  traceSlots.textContent = pretty(trace.slots || {});
  traceCitations.textContent = pretty(trace.citations || []);
  traceTools.textContent = pretty(trace.tool_calls || []);
  traceSummary.textContent = pretty(trace.decision_summary || []);
}

function renderMessage(role, text, files = []) {
  const node = document.createElement("div");
  node.className = `message ${role}`;
  node.innerHTML = escapeHtml(text).replace(/\n/g, "<br>");
  if (files.length) {
    const fileBox = document.createElement("div");
    fileBox.className = "message-files";
    fileBox.innerHTML = files
      .map((file) => `<span class="file-badge">${escapeHtml(file.name || file.stored_name || file)}</span>`)
      .join("");
    node.appendChild(fileBox);
  }
  chatLog.appendChild(node);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function renderSelectedFiles(files, target) {
  target.innerHTML = files.length
    ? files.map((file) => `<span class="file-badge">${escapeHtml(file.name)}</span>`).join("")
    : "";
}

async function sendChat(event) {
  event.preventDefault();
  const message = userInput.value.trim();
  if (!message && !state.chatFiles.length) return;

  const currentFiles = [...state.chatFiles];
  renderMessage("user", message || "上传了附件", currentFiles);

  const payload = new FormData();
  payload.set("session_id", state.sessionId);
  payload.set("message", message);
  payload.set("api_key", state.apiKey);
  payload.set("model", state.model);
  payload.set("backend", state.backend);
  payload.set("base_url", state.baseUrl);
  currentFiles.forEach((file) => payload.append("files", file));

  userInput.value = "";
  state.chatFiles = [];
  chatFiles.value = "";
  renderSelectedFiles([], chatFileStrip);

  try {
    const response = await fetch("/api/chat", { method: "POST", body: payload });
    const data = await response.json();
    state.sessionId = data.session_id;
    sessionIdField.value = state.sessionId;
    renderMessage("assistant", data.reply || "本轮没有拿到回复。", data.uploaded_files || []);
    renderSummary(data);
    renderTrace(data.trace || {});
    renderOverview(data.admin || bootstrap.overview || {});
    if (data.uploaded_files?.length) {
      renderEvidenceState({
        files: [...(data.uploaded_files || [])],
        structured: data.trace?.slots || {},
      });
    }
    if (data.needs_api_key || data.needs_base_url) {
      openSettingsModal();
    }
  } catch (error) {
    renderMessage("assistant", `当前请求失败：${error.message}`);
  }
}

async function submitEvidence(event) {
  event.preventDefault();
  const payload = new FormData(evidenceForm);
  payload.set("session_id", state.sessionId);
  try {
    const response = await fetch("/api/evidence", { method: "POST", body: payload });
    const data = await response.json();
    if (!data.ok) throw new Error(data.error || "上传失败");
    const fields = Object.keys(data.evidence_state?.fields || {});
    uploadState.textContent = [
      (data.uploaded_files || []).length ? `已新增 ${data.uploaded_files.length} 个附件` : "",
      fields.length ? `当前证据字段：${fields.join("、")}` : "",
    ]
      .filter(Boolean)
      .join("；");
    renderEvidenceState(data.snapshot?.evidence || {});
    renderOverview(data.admin || bootstrap.overview || {});
  } catch (error) {
    uploadState.textContent = `上传失败：${error.message}`;
  }
}

function renderEvidenceState(evidence = {}) {
  const files = evidence.files || [];
  const structured = evidence.structured || {};
  const blocks = [];
  if (files.length) {
    blocks.push(
      ...files.map(
        (file) => `<div class="stack-item"><strong>${escapeHtml(file.name)}</strong><p>${escapeHtml(file.kind)} · 已进入当前会话证据池</p></div>`
      )
    );
  }
  if (Object.keys(structured).length) {
    blocks.push(`<div class="stack-item"><strong>结构化字段</strong><p>${escapeHtml(Object.entries(structured).map(([k, v]) => `${k}: ${v}`).join("；"))}</p></div>`);
  }
  evidenceList.innerHTML = blocks.join("") || `<div class="stack-item"><p>当前还没有上传证据。</p></div>`;
}

async function refreshOverview() {
  const response = await fetch("/api/admin/overview");
  const data = await response.json();
  if (data.ok) renderOverview(data.overview || {});
}

async function resetSession() {
  await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: state.sessionId }),
  });
  state.sessionId = `S-${Math.random().toString(16).slice(2, 10)}`;
  sessionIdField.value = state.sessionId;
  chatLog.innerHTML = "";
  userInput.value = "";
  state.chatFiles = [];
  renderSelectedFiles([], chatFileStrip);
  renderSummary({});
  renderTrace({});
  uploadState.textContent = "会话已重置。";
  evidenceList.innerHTML = `<div class="stack-item"><p>当前还没有上传证据。</p></div>`;
  renderMessage("assistant", bootstrap.welcome_message || "新的会话已开始。");
}

function openTrace() {
  traceDrawer.classList.add("open");
  traceDrawer.setAttribute("aria-hidden", "false");
}

function closeTrace() {
  traceDrawer.classList.remove("open");
  traceDrawer.setAttribute("aria-hidden", "true");
}

function openSettingsModal() {
  settingsModal.classList.remove("hidden");
  backendInput.value = state.backend;
  apiKeyInput.value = state.apiKey;
  modelInput.value = state.model;
  baseUrlInput.value = state.baseUrl;
}

function closeSettingsModal() {
  settingsModal.classList.add("hidden");
}

function saveSettings() {
  state.backend = inferBackend(modelInput.value, backendInput.value, baseUrlInput.value.trim());
  state.apiKey = apiKeyInput.value.trim();
  state.model = modelInput.value.trim() || bootstrap.default_model || "glm-4-flash";
  state.baseUrl = baseUrlInput.value.trim();
  localStorage.setItem("ai_cs_backend", state.backend);
  localStorage.setItem("ai_cs_api_key", state.apiKey);
  localStorage.setItem("ai_cs_model", state.model);
  localStorage.setItem("ai_cs_base_url", state.baseUrl);
  renderModelState();
  closeSettingsModal();
}

function init() {
  welcomeText.textContent =
    bootstrap.welcome_message ||
    bootstrap.error ||
    "当前工作台还没有完成初始化，请先检查 seed 状态。";
  renderStats(bootstrap.data_summary || {});
  renderPromptChips(bootstrap.quick_prompts || []);
  renderOverview(bootstrap.overview || {});
  renderModelState();
  renderSummary({});
  renderTrace({});
  renderEvidenceState({});
  sessionIdField.value = state.sessionId;
  renderMessage(
    "assistant",
    bootstrap.error
      ? `启动失败：${bootstrap.error}`
      : bootstrap.welcome_message || "你好，告诉我具体问题，我会按事实和规则帮你拆。"
  );
  if (!state.apiKey) openSettingsModal();
}

navList?.addEventListener("click", (event) => {
  const target = event.target.closest(".nav-item");
  if (!target) return;
  switchView(target.dataset.view);
});

document.getElementById("refreshOverviewBtn")?.addEventListener("click", refreshOverview);
document.getElementById("resetSessionBtn")?.addEventListener("click", resetSession);
document.getElementById("toggleTraceBtn")?.addEventListener("click", openTrace);
document.getElementById("closeTraceBtn")?.addEventListener("click", closeTrace);
document.getElementById("openSettingsBtn")?.addEventListener("click", openSettingsModal);
document.getElementById("closeSettingsBtn")?.addEventListener("click", closeSettingsModal);
document.getElementById("saveSettingsBtn")?.addEventListener("click", saveSettings);
chatForm?.addEventListener("submit", sendChat);
evidenceForm?.addEventListener("submit", submitEvidence);
actionsList?.addEventListener("click", (event) => {
  const target = event.target.closest(".action-chip");
  if (!target) return;
  switchView("conversation");
  userInput.value = target.dataset.action || "";
  userInput.focus();
});

chatFiles?.addEventListener("change", () => {
  state.chatFiles = [...chatFiles.files];
  renderSelectedFiles(state.chatFiles, chatFileStrip);
});

evidenceFiles?.addEventListener("change", () => {
  state.evidenceFiles = [...evidenceFiles.files];
});

window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    closeTrace();
    closeSettingsModal();
  }
});

init();
