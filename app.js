/* StatPilot AI — Analytical Studio Frontend */

const state = {
  datasetId: null,
  profile: null,
  chartCounter: 0,
  user: null,
  conversationId: null,
  authMode: "login",
  historyCache: [],
  renderedCharts: [], // { id, figure }
};

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtText(str) {
  let s = escapeHtml(str ?? "");
  s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/`(.+?)`/g, "<code>$1</code>");
  return s;
}

function stripMd(str) {
  return String(str ?? "").replace(/\*\*/g, "").replace(/`/g, "");
}

function showToast(message, type = "info", durationMs = 3000) {
  const stack = el("toastStack");
  if (!stack) return;
  const t = document.createElement("div");
  t.className = `toast ${type}`;
  const icon = type === "success" ? "✓" : type === "error" ? "⚠" : "ℹ";
  t.innerHTML = `<span>${icon}</span><span>${escapeHtml(message)}</span>`;
  stack.appendChild(t);
  setTimeout(() => {
    t.style.opacity = "0";
    t.style.transform = "translateY(8px)";
    t.style.transition = "all 0.2s ease";
    setTimeout(() => t.remove(), 220);
  }, durationMs);
}

/* ---------- Theme (Light / Dark) & Plotly Restyling ---------- */

function getTheme() {
  return document.documentElement.getAttribute("data-theme") || "light";
}

function buildThemedLayout(rawLayout) {
  const dark = getTheme() === "dark";
  const layout = JSON.parse(JSON.stringify(rawLayout || {}));
  layout.paper_bgcolor = dark ? "#111827" : "#ffffff";
  layout.plot_bgcolor = dark ? "#111827" : "#ffffff";
  layout.font = Object.assign({}, layout.font, {
    color: dark ? "#cbd5e1" : "#334155",
    family: "Inter, system-ui, sans-serif",
  });
  if (layout.title) {
    if (typeof layout.title === "string") {
      layout.title = { text: layout.title, font: { color: dark ? "#f1f5f9" : "#0f172a", size: 14.5 } };
    } else {
      layout.title.font = Object.assign({}, layout.title.font, { color: dark ? "#f1f5f9" : "#0f172a" });
    }
  }
  const gridColor = dark ? "#1e293b" : "#e2e8f0";
  const zeroColor = dark ? "#334155" : "#cbd5e1";
  layout.xaxis = Object.assign({}, layout.xaxis, { gridcolor: gridColor, zerolinecolor: zeroColor });
  layout.yaxis = Object.assign({}, layout.yaxis, { gridcolor: gridColor, zerolinecolor: zeroColor });
  return layout;
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("statpilot_theme", theme);
  el("themeIcon").textContent = theme === "dark" ? "☀" : "☾";
  if (window.Plotly) {
    state.renderedCharts.forEach((c) => {
      const node = document.getElementById(c.id);
      if (node) {
        Plotly.relayout(node, buildThemedLayout(c.figure.layout));
      }
    });
  }
}

function resizeAllCharts() {
  if (!window.Plotly) return;
  setTimeout(() => {
    state.renderedCharts.forEach((c) => {
      const node = document.getElementById(c.id);
      if (node) Plotly.Plots.resize(node);
    });
  }, 240);
}

/* ---------- Status & Datasets ---------- */

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const dot = el("aiDot");
    const label = el("aiStatusLabel");
    if (data.ai_configured || data.openai_configured) {
      dot.classList.add("openai");
      const prov = (data.ai_provider || "openai").toUpperCase();
      label.textContent = `${prov}: ${data.ai_model || data.openai_model}`;
    } else {
      dot.classList.remove("openai");
      label.textContent = "Connect AI · Rule Engine";
    }
    const activeLibs = Object.entries(data.available_libraries || {})
      .filter(([, ok]) => ok)
      .map(([name]) => name);
    el("libStatusText").textContent = `Python Engine · ${activeLibs.length} libraries active`;
    if (data.ai_provider && data.ai_provider !== "none" && el("aiProviderSelect")) {
      el("aiProviderSelect").value = data.ai_provider;
      el("baseUrlWrap")?.classList.toggle("hidden", data.ai_provider !== "custom");
    }
    if (data.ai_model || data.openai_model) {
      el("modelInput").value = data.ai_model || data.openai_model;
    }
  } catch {
    el("libStatusText").textContent = "Engine offline";
  }
}

async function loadDatasetList(selectId = null, autoShowReady = false) {
  const res = await fetch("/api/datasets");
  const list = await res.json();
  const sel = el("datasetSelect");
  sel.innerHTML = "";
  list.forEach((ds) => {
    const opt = document.createElement("option");
    opt.value = ds.dataset_id;
    const tag = ds.is_sample ? " (sample)" : "";
    opt.textContent = `${ds.filename}${tag} · ${ds.row_count.toLocaleString()}`;
    sel.appendChild(opt);
  });
  const target = selectId || (list.length ? list[0].dataset_id : null);
  if (target) {
    sel.value = target;
    await loadDatasetProfile(target, { showReady: autoShowReady });
  }
}

function clearChatMessages({ resetConv = true } = {}) {
  const stream = el("chatStream");
  stream.querySelectorAll(".user-bubble, .report-card, .loading-card, .history-banner").forEach((n) => n.remove());
  state.renderedCharts = [];
  el("welcomeState").classList.remove("hidden");
  if (resetConv) {
    state.conversationId = null;
    document.querySelectorAll(".history-item.active").forEach((n) => n.classList.remove("active"));
  }
}

async function loadDatasetDashboard(datasetId) {
  const kpiWrap = el("dashboardKpis");
  const chartWrap = el("dashboardCharts");
  if (!kpiWrap || !chartWrap) return;
  kpiWrap.innerHTML = `<div class="dash-kpi"><div class="dash-kpi-label">Building Dashboard…</div><div class="dash-kpi-val">…</div></div>`;
  chartWrap.innerHTML = "";

  try {
    const res = await fetch(`/api/datasets/${encodeURIComponent(datasetId)}/dashboard`);
    if (!res.ok) throw new Error("Could not build dashboard");
    const dash = await res.json();

    // Render KPI row
    kpiWrap.innerHTML = "";
    (dash.kpis || []).forEach((k) => {
      const card = document.createElement("div");
      card.className = "dash-kpi";
      card.innerHTML = `
        <div class="dash-kpi-label">${escapeHtml(k.label)}</div>
        <div class="dash-kpi-val">${escapeHtml(k.value)}</div>
        <div class="dash-kpi-sub">${escapeHtml(k.sub || "")}</div>
      `;
      kpiWrap.appendChild(card);
    });

    // Render 2x2 interactive Plotly charts
    chartWrap.innerHTML = "";
    // Remove stale dashboard chart refs so resize/theme only tracks mounted nodes
    state.renderedCharts = state.renderedCharts.filter((c) => !c.isDashboard);

    (dash.charts || []).forEach((ch, idx) => {
      const cid = `dash-plot-${datasetId}-${idx}`;
      const card = document.createElement("div");
      card.className = "dash-chart-card";
      card.innerHTML = `
        <div class="dash-chart-head">
          <div class="dash-chart-title">${escapeHtml(ch.title)}</div>
          <div class="dash-chart-sub">${escapeHtml(ch.subtitle || "")}</div>
        </div>
        <div id="${cid}" class="dash-plotly"></div>
      `;
      chartWrap.appendChild(card);

      if (window.Plotly && ch.plotly_figure) {
        const node = document.getElementById(cid);
        Plotly.newPlot(node, ch.plotly_figure.data || [], buildThemedLayout(ch.plotly_figure.layout), {
          responsive: true,
          displayModeBar: false,
        });
        state.renderedCharts.push({ id: cid, figure: ch.plotly_figure, isDashboard: true });
      }
    });
  } catch (err) {
    kpiWrap.innerHTML = "";
    chartWrap.innerHTML = `<div class="warning-box">⚠ Could not render dashboard preview: ${escapeHtml(err.message)}</div>`;
  }
}

function renderReadyPanel(profile) {
  el("heroDropzone").classList.add("hidden");
  const panel = el("datasetReadyPanel");
  panel.classList.remove("hidden");

  const sheetInfo = profile.active_sheet ? ` · Sheet: ${profile.active_sheet}` : "";
  el("readyTitle").textContent = `${profile.filename}${profile.is_sample ? " (Sample)" : ""} — Live Dashboard`;
  el("readyMeta").textContent =
    `${profile.row_count.toLocaleString()} rows × ${profile.column_count} cols${sheetInfo} · ` +
    `${profile.numeric_columns.length} numeric · ${profile.categorical_columns.length} categorical · ` +
    `${profile.boolean_columns.length} binary · ${profile.datetime_columns.length} date`;

  const qn = el("qualityNotes");
  qn.innerHTML = "";
  (profile.data_quality_notes || []).forEach((note) => {
    const chip = document.createElement("div");
    const isWarn = /missing|duplicate|small|no date/i.test(note) && !/no missing/i.test(note);
    chip.className = `quality-chip${isWarn ? " warn" : ""}`;
    chip.textContent = `${isWarn ? "⚠ " : "✓ "}${note}`;
    qn.appendChild(chip);
  });

  renderScenarioGrid(profile.scenario_suggestions || []);
  loadDatasetDashboard(profile.dataset_id);
}

function renderColumnList(filter = "") {
  const colList = el("columnList");
  colList.innerHTML = "";
  const cols = state.profile?.columns || [];
  const q = filter.trim().toLowerCase();
  const filtered = q ? cols.filter((c) => c.name.toLowerCase().includes(q) || c.semantic_type.includes(q)) : cols;

  if (!filtered.length) {
    colList.innerHTML = `<div class="history-empty-card"><div class="history-empty-sub">No matching columns.</div></div>`;
    return;
  }

  filtered.forEach((col) => {
    const card = document.createElement("div");
    card.className = "col-item";
    const meta =
      col.semantic_type === "numeric" && col.summary?.mean !== undefined
        ? `μ=${col.summary.mean} · [${col.summary.min}, ${col.summary.max}]`
        : col.missing_count > 0
        ? `${col.unique_count} unique · ${col.missing_count} missing`
        : `${col.unique_count} unique values`;
    card.innerHTML = `
      <div class="col-top">
        <span class="col-name" title="${escapeHtml(col.name)}">${escapeHtml(col.name)}</span>
        <span class="type-badge type-${col.semantic_type}">${col.semantic_type.slice(0, 4)}</span>
      </div>
      <div class="col-meta tabular">${escapeHtml(meta)}</div>
    `;
    colList.appendChild(card);
  });
}

async function loadDatasetProfile(datasetId, { showReady = true, resetChat = false } = {}) {
  const res = await fetch(`/api/datasets/${encodeURIComponent(datasetId)}`);
  if (!res.ok) return;
  const profile = await res.json();
  state.datasetId = datasetId;
  state.profile = profile;

  const sheetLabel = profile.active_sheet ? ` [${profile.active_sheet}]` : "";
  el("activeDsText").textContent = `${profile.filename}${sheetLabel} · ${profile.row_count.toLocaleString()} × ${profile.column_count}`;
  el("statRows").textContent = profile.row_count.toLocaleString();
  el("statCols").textContent = profile.column_count;
  el("statDupes").textContent = profile.duplicate_rows;
  el("deleteDsBtn").classList.toggle("hidden", !!profile.is_sample);

  const sheetWrap = el("sheetPickerWrap");
  const sheetSel = el("sheetSelect");
  if (profile.sheet_names && profile.sheet_names.length > 1) {
    sheetSel.innerHTML = "";
    profile.sheet_names.forEach((sh) => {
      const opt = document.createElement("option");
      opt.value = sh;
      opt.textContent = sh;
      sheetSel.appendChild(opt);
    });
    sheetSel.value = profile.active_sheet || profile.sheet_names[0];
    sheetWrap.classList.remove("hidden");
  } else {
    sheetWrap.classList.add("hidden");
  }

  renderColumnList(el("columnSearchInput")?.value || "");

  if (resetChat) clearChatMessages();
  if (showReady) {
    renderReadyPanel(profile);
  } else {
    renderScenarioGrid(profile.scenario_suggestions || []);
  }
}

function renderScenarioGrid(suggestions) {
  const grid = el("scenarioGrid");
  grid.innerHTML = "";
  suggestions.forEach((s) => {
    const card = document.createElement("div");
    card.className = "scenario-card";
    card.innerHTML = `
      <div class="scenario-tag">${escapeHtml(s.label)}</div>
      <div class="scenario-q">${escapeHtml(s.question)}</div>
    `;
    card.addEventListener("click", () => submitQuestion(s.question));
    grid.appendChild(card);
  });
}

async function handleFileUpload(file) {
  if (!file) return;
  const sideStatus = el("uploadStatus");
  const heroStatus = el("heroUploadStatus");
  [sideStatus, heroStatus].forEach((s) => {
    if (!s) return;
    s.className = "upload-status";
    s.textContent = `Profiling ${file.name}…`;
    s.classList.remove("hidden");
  });

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/datasets/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    sideStatus.textContent = `Loaded ${data.filename} (${data.row_count.toLocaleString()} × ${data.column_count})`;
    heroStatus.classList.add("hidden");
    clearChatMessages();
    await loadDatasetList(data.dataset_id, true);
    showToast(`Dataset "${data.filename}" ready (${data.row_count.toLocaleString()} rows)`, "success");
    closeMobileDrawer();
  } catch (err) {
    [sideStatus, heroStatus].forEach((s) => {
      if (!s) return;
      s.classList.add("error");
      s.textContent = `Error: ${err.message}`;
    });
    showToast(`Upload failed: ${err.message}`, "error", 4200);
  } finally {
    el("fileInput").value = "";
  }
}

async function handleSheetSwitch(sheetName) {
  if (!state.datasetId || !sheetName) return;
  const res = await fetch(`/api/datasets/${encodeURIComponent(state.datasetId)}/sheet`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sheet_name: sheetName }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(`Sheet error: ${data.detail}`, "error");
    return;
  }
  await loadDatasetProfile(state.datasetId, { showReady: true, resetChat: true });
  showToast(`Switched to sheet "${sheetName}"`, "info");
}

async function handleDeleteDataset() {
  if (!state.datasetId || state.profile?.is_sample) return;
  const name = state.profile.filename;
  const res = await fetch(`/api/datasets/${encodeURIComponent(state.datasetId)}`, { method: "DELETE" });
  if (res.ok) {
    el("uploadStatus").classList.add("hidden");
    clearChatMessages();
    el("datasetReadyPanel").classList.add("hidden");
    el("heroDropzone").classList.remove("hidden");
    await loadDatasetList(null, false);
    showToast(`Removed "${name}"`, "info");
  }
}

/* ---------- Auth & Chat History ---------- */

function getInitials(name) {
  const parts = String(name || "U").trim().split(/\s+/);
  return ((parts[0]?.[0] || "") + (parts[1]?.[0] || "")).toUpperCase() || "U";
}

function formatShortDate(isoStr) {
  try {
    const d = new Date(isoStr);
    const diffMin = Math.floor((Date.now() - d.getTime()) / 60000);
    if (diffMin < 1) return "just now";
    if (diffMin < 60) return `${diffMin}m ago`;
    const diffHr = Math.floor(diffMin / 60);
    if (diffHr < 24) return `${diffHr}h ago`;
    return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  } catch {
    return "";
  }
}

function updateAuthUI() {
  const userCard = el("userCard");
  const topBtn = el("authTopBtn");
  const signedOutBox = el("historySignedOut");
  const historyList = el("historyList");
  const historySearchWrap = el("historySearchWrap");

  if (state.user) {
    userCard.classList.remove("hidden");
    el("userAvatar").textContent = getInitials(state.user.name);
    el("userName").textContent = state.user.name;
    el("userEmail").textContent = state.user.email;
    topBtn.textContent = state.user.name.split(" ")[0];
    topBtn.classList.add("signed-in");
    signedOutBox.classList.add("hidden");
    historySearchWrap.classList.remove("hidden");
    historyList.classList.remove("hidden");
  } else {
    userCard.classList.add("hidden");
    topBtn.textContent = "Sign In";
    topBtn.classList.remove("signed-in");
    signedOutBox.classList.remove("hidden");
    historySearchWrap.classList.add("hidden");
    historyList.classList.add("hidden");
    historyList.innerHTML = "";
    state.historyCache = [];
  }
}

async function fetchCurrentUser() {
  try {
    const res = await fetch("/api/auth/me");
    const data = await res.json();
    state.user = data.user || null;
  } catch {
    state.user = null;
  }
  updateAuthUI();
  if (state.user) await loadChatHistory();
}

function renderChatHistoryList(filter = "") {
  const container = el("historyList");
  container.innerHTML = "";
  const q = filter.trim().toLowerCase();
  const list = q
    ? state.historyCache.filter(
        (c) => (c.title || "").toLowerCase().includes(q) || (c.dataset_name || "").toLowerCase().includes(q)
      )
    : state.historyCache;

  if (!list.length) {
    container.innerHTML = `<div class="history-empty-card"><div class="history-empty-sub">${
      q ? "No chats match your search." : "No saved chats yet. Ask a question to start your history!"
    }</div></div>`;
    return;
  }

  list.forEach((conv) => {
    const item = document.createElement("div");
    item.className = `history-item${conv.id === state.conversationId ? " active" : ""}`;
    item.innerHTML = `
      <div class="history-title" title="${escapeHtml(conv.title)}">${escapeHtml(conv.title)}</div>
      <div class="history-meta">${escapeHtml(conv.dataset_name || "Dataset")} · ${conv.message_count || 1} q · ${formatShortDate(conv.updated_at)}</div>
      <button type="button" class="history-del" title="Delete chat" aria-label="Delete chat">×</button>
    `;
    item.addEventListener("click", (e) => {
      if (e.target.classList.contains("history-del")) return;
      openConversation(conv.id);
    });
    item.querySelector(".history-del").addEventListener("click", async (e) => {
      e.stopPropagation();
      await deleteConversation(conv.id);
    });
    container.appendChild(item);
  });
}

async function loadChatHistory() {
  if (!state.user) return;
  const res = await fetch("/api/conversations");
  if (!res.ok) return;
  state.historyCache = await res.json();
  renderChatHistoryList(el("historySearchInput")?.value || "");
}

async function openConversation(conversationId) {
  const res = await fetch(`/api/conversations/${encodeURIComponent(conversationId)}`);
  if (!res.ok) {
    showToast("Could not load saved chat.", "error");
    return;
  }
  const conv = await res.json();
  state.conversationId = conv.id;

  const stream = el("chatStream");
  stream.querySelectorAll(".user-bubble, .report-card, .loading-card, .history-banner").forEach((n) => n.remove());
  state.renderedCharts = [];
  el("welcomeState").classList.add("hidden");

  const banner = document.createElement("div");
  banner.className = "active-ds-pill history-banner";
  banner.innerHTML = `<span class="ds-dot"></span>Saved chat · ${escapeHtml(conv.dataset_name || "Dataset")} · ${formatShortDate(conv.updated_at)}`;
  stream.appendChild(banner);

  (conv.messages || []).forEach((msg) => {
    if (msg.role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "user-bubble";
      bubble.textContent = msg.content;
      stream.appendChild(bubble);
    } else if (msg.report) {
      appendReportCard(msg.report, { scroll: false });
    }
  });

  if (conv.dataset_id) {
    const sel = el("datasetSelect");
    if ([...sel.options].some((o) => o.value === conv.dataset_id)) {
      sel.value = conv.dataset_id;
      await loadDatasetProfile(conv.dataset_id, { showReady: false, resetChat: false });
    }
  }
  renderChatHistoryList(el("historySearchInput")?.value || "");
  stream.scrollTop = 0;
  closeMobileDrawer();
}

async function deleteConversation(conversationId) {
  const res = await fetch(`/api/conversations/${encodeURIComponent(conversationId)}`, { method: "DELETE" });
  if (res.ok) {
    if (state.conversationId === conversationId) {
      clearChatMessages({ resetConv: true });
      if (state.profile) renderReadyPanel(state.profile);
    }
    await loadChatHistory();
    showToast("Conversation deleted", "info");
  }
}

function setAuthMode(mode) {
  state.authMode = mode;
  const isReg = mode === "register";
  el("authTabLogin").classList.toggle("active", !isReg);
  el("authTabRegister").classList.toggle("active", isReg);
  el("authNameWrap").classList.toggle("hidden", !isReg);
  el("authModalTitle").textContent = isReg ? "Create your VeriStat AI account" : "Sign in to VeriStat AI";
  el("authSubmitBtn").textContent = isReg ? "Create Account" : "Sign In";
  el("authError").classList.add("hidden");
}

function openAuthModal(mode = "login") {
  setAuthMode(mode);
  el("authModal").classList.remove("hidden");
  setTimeout(() => (mode === "register" ? el("authNameInput") : el("authEmailInput")).focus(), 40);
}

function setSidebarTab(tab) {
  const isHist = tab === "history";
  el("tabHistoryBtn").classList.toggle("active", isHist);
  el("tabHistoryBtn").setAttribute("aria-selected", String(isHist));
  el("tabColumnsBtn").classList.toggle("active", !isHist);
  el("tabColumnsBtn").setAttribute("aria-selected", String(!isHist));
  el("historyPane").classList.toggle("hidden", !isHist);
  el("columnsPane").classList.toggle("hidden", isHist);
}

function closeMobileDrawer() {
  el("appShell").classList.remove("mobile-drawer-open");
}

/* ---------- 7-Part Report Renderer ---------- */

function renderTable(table) {
  if (!table || !table.headers || !table.rows) return "";
  const thead = `<tr>${table.headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}</tr>`;
  const tbody = table.rows
    .map((r) => `<tr>${r.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
    .join("");
  return `<div class="data-table-wrap"><table class="data-table"><thead>${thead}</thead><tbody>${tbody}</tbody></table></div>`;
}

function probBadge(kind) {
  if (kind === "empirical_actual") return `<span class="badge badge-prob-actual">ACTUAL EMPIRICAL</span>`;
  if (kind === "ml_predicted") return `<span class="badge badge-prob-ml">ML PREDICTED</span>`;
  if (kind === "theoretical_distribution") return `<span class="badge badge-prob-theo">THEORETICAL FIT</span>`;
  return "";
}

function riskBadge(risk) {
  if (!risk) return "";
  const cls = risk.includes("High") ? "badge-risk-high" : risk.includes("Medium") ? "badge-risk-medium" : "badge-risk-low";
  return `<span class="badge ${cls}">${escapeHtml(risk)}</span>`;
}

function categoryLabel(cat) {
  return (cat || "analysis").replaceAll("_", " ").toUpperCase();
}

function buildCopySummary(data) {
  const m = data.statistical_method;
  const c = data.calculation;
  const r = data.result;
  return [
    `Question: ${data.query}`,
    ``,
    `1. Direct Answer: ${stripMd(data.direct_answer)}`,
    `2. Statistical Method: ${m.method_name} (${m.formula})`,
    `3. Calculation (n=${c.sample_size}/${c.total_rows_in_dataset}): ${c.formula_substituted}`,
    `4. Result: ${r.headline_value}${r.decision ? ` — ${r.decision}` : ""}`,
    `5. Interpretation: ${stripMd(data.interpretation)}`,
    `6. Business Recommendation: ${stripMd(data.business_recommendation)}`,
  ].join("\n");
}

function appendReportCard(data, { scroll = true } = {}) {
  const stream = el("chatStream");
  const card = document.createElement("article");
  card.className = "report-card";
  const m = data.statistical_method;
  const c = data.calculation;
  const r = data.result;
  const v = data.visualization;
  const cardId = ++state.chartCounter;
  const chartId = `plotly-chart-${cardId}`;
  const hasViz = Boolean(v.plotly_figure || v.table);

  const checkChips = (m.assumption_checks || [])
    .map((ch) => {
      const cls = ch.passed === true ? "pass" : ch.passed === false ? "fail" : "";
      const icon = ch.passed === true ? "✓" : ch.passed === false ? "⚠" : "ℹ";
      return `<div class="check-chip ${cls}" title="${escapeHtml(ch.note)}">${icon} ${escapeHtml(ch.check)}${
        ch.p_value !== null && ch.p_value !== undefined ? ` (p=${ch.p_value})` : ""
      }</div>`;
    })
    .join("");

  const kpis = (r.key_metrics || [])
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(k.label)}</div>
        <div class="kpi-value">${escapeHtml(k.value)}</div>
      </div>`
    )
    .join("");

  const warningsHtml = (r.warnings || []).map((w) => `<div class="warning-box">⚠ ${escapeHtml(w)}</div>`).join("");
  const followupsHtml = (data.follow_up_questions || [])
    .map((fq) => `<button type="button" class="followup-chip" data-q="${escapeHtml(fq)}">↳ ${escapeHtml(fq)}</button>`)
    .join("");

  card.innerHTML = `
    <div class="report-header">
      <div class="pill-group">
        <span class="badge badge-cat">${escapeHtml(categoryLabel(m.category))}</span>
        ${probBadge(m.probability_kind)}
        ${riskBadge(r.risk_category)}
        <span class="badge badge-source">${escapeHtml(data.planner_source)}</span>
      </div>
      <div class="report-actions">
        <button type="button" class="action-chip" data-act="copy" title="Copy plain-text summary">⧉ Copy Summary</button>
        ${v.plotly_figure ? `<button type="button" class="action-chip" data-act="png" title="Download chart as PNG">↓ Export PNG</button>` : ""}
      </div>
    </div>

    <!-- Clean Direct NLP Answer (shown by default) -->
    <div class="direct-nlp-lead">
      <p class="direct-nlp-text">${fmtText(data.direct_answer)}</p>
      ${data.business_recommendation ? `<div class="direct-nlp-rec"><strong>Recommendation:</strong> ${fmtText(data.business_recommendation)}</div>` : ""}
      ${followupsHtml ? `<div class="followup-row">${followupsHtml}</div>` : ""}
    </div>

    <!-- Show / Hide Full Statistical Explanation Bar -->
    <div class="explain-toggle-bar">
      <button type="button" class="explain-toggle-btn" data-act="toggle-explain" aria-expanded="false">
        <span data-label>Show Explanation</span>
        <span data-arrow>▾</span>
      </button>
      <span class="explain-hint">Includes method, formula, sample size (n=${c.sample_size.toLocaleString()}), assumptions, calculation steps &amp; chart</span>
    </div>

    <!-- Collapsible Full Statistical Explanation Drawer -->
    <div class="explain-drawer hidden" data-drawer>
      <nav class="jump-bar" aria-label="Jump to report section">
        <button type="button" class="jump-pill" data-jump="s2">Method</button>
        <button type="button" class="jump-pill" data-jump="s3">Calculation</button>
        <button type="button" class="jump-pill" data-jump="s4">Result</button>
        ${hasViz ? `<button type="button" class="jump-pill" data-jump="s5">Visualization</button>` : ""}
        <button type="button" class="jump-pill" data-jump="s6">Interpretation</button>
        <button type="button" class="jump-pill" data-jump="s7">Action</button>
      </nav>

      <div class="report-section" data-sec="s2">
        <div class="sec-title"><span class="sec-num">1</span> Statistical Method</div>
        <div class="method-name">${escapeHtml(m.method_name)}</div>
        <div class="formula-box">${escapeHtml(m.formula)}</div>
        ${m.assumptions?.length ? `<ul class="assumption-list">${m.assumptions.map((a) => `<li>${escapeHtml(a)}</li>`).join("")}</ul>` : ""}
        ${checkChips ? `<div class="check-grid">${checkChips}</div>` : ""}
      </div>

      <div class="report-section" data-sec="s3">
        <div class="sec-title"><span class="sec-num">2</span> Calculation</div>
        <div class="calc-meta tabular">
          <span><strong>Sample Size (n):</strong> ${c.sample_size.toLocaleString()} / ${c.total_rows_in_dataset.toLocaleString()} rows</span>
          <span><strong>Missing Excluded:</strong> ${c.missing_excluded.toLocaleString()}</span>
          <span><strong>Unit:</strong> ${escapeHtml(c.unit_of_analysis)}</span>
        </div>
        <div class="formula-box">${escapeHtml(c.formula_substituted)}</div>
        ${
          c.steps?.length
            ? `<details class="audit-details" open><summary>Step-by-step audit trail (${c.steps.length} steps)</summary><ol class="calc-steps">${c.steps.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ol></details>`
            : ""
        }
      </div>

      <div class="report-section" data-sec="s4">
        <div class="sec-title"><span class="sec-num">3</span> Result</div>
        ${kpis ? `<div class="kpi-grid">${kpis}</div>` : ""}
        ${r.decision ? `<div class="decision-banner">${escapeHtml(r.decision)}</div>` : ""}
        ${warningsHtml}
      </div>

      ${
        hasViz
          ? `<div class="report-section" data-sec="s5">
              <div class="sec-title"><span class="sec-num">4</span> Visualization &amp; Summary Table</div>
              ${v.plotly_figure ? `<div id="${chartId}" class="plotly-container"></div>` : ""}
              ${v.table ? renderTable(v.table) : ""}
            </div>`
          : ""
      }

      <div class="report-section" data-sec="s6">
        <div class="sec-title"><span class="sec-num">5</span> Detailed Interpretation</div>
        <p class="prose-text">${fmtText(data.interpretation)}</p>
      </div>

      <div class="report-section" data-sec="s7">
        <div class="sec-title"><span class="sec-num">6</span> Business Recommendation</div>
        <div class="rec-box">${fmtText(data.business_recommendation)}</div>
      </div>
    </div>
  `;

  card.querySelectorAll(".followup-chip").forEach((btn) => {
    btn.addEventListener("click", () => submitQuestion(btn.dataset.q));
  });

  card.querySelectorAll(".jump-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = card.querySelector(`[data-sec="${btn.dataset.jump}"]`);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  });

  // Render Plotly lazily when "Show Explanation" is first opened so layout width is exact
  let chartRendered = false;
  const ensureChartRendered = () => {
    if (!chartRendered && v.plotly_figure && window.Plotly) {
      const plotEl = document.getElementById(chartId);
      if (plotEl) {
        const fig = v.plotly_figure;
        Plotly.newPlot(plotEl, fig.data || [], buildThemedLayout(fig.layout), { responsive: true, displayModeBar: true });
        state.renderedCharts.push({ id: chartId, figure: fig, isDashboard: false });
        chartRendered = true;
      }
    } else if (chartRendered && window.Plotly) {
      const plotEl = document.getElementById(chartId);
      if (plotEl) Plotly.Plots.resize(plotEl);
    }
  };

  const toggleBtn = card.querySelector('[data-act="toggle-explain"]');
  const drawer = card.querySelector("[data-drawer]");
  if (toggleBtn && drawer) {
    toggleBtn.addEventListener("click", () => {
      const isHidden = drawer.classList.toggle("hidden");
      toggleBtn.setAttribute("aria-expanded", String(!isHidden));
      toggleBtn.querySelector("[data-label]").textContent = isHidden ? "Show Explanation" : "Hide Explanation";
      toggleBtn.querySelector("[data-arrow]").textContent = isHidden ? "▾" : "▴";
      if (!isHidden) {
        requestAnimationFrame(() => ensureChartRendered());
      }
    });
  }

  const copyBtn = card.querySelector('[data-act="copy"]');
  if (copyBtn) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(buildCopySummary(data));
        showToast("Summary copied to clipboard", "success");
      } catch {
        showToast("Could not access clipboard", "error");
      }
    });
  }

  const pngBtn = card.querySelector('[data-act="png"]');
  if (pngBtn) {
    pngBtn.addEventListener("click", () => {
      // Ensure explanation drawer is open & chart rendered before downloading
      if (drawer && drawer.classList.contains("hidden") && toggleBtn) {
        toggleBtn.click();
      }
      setTimeout(() => {
        const node = document.getElementById(chartId);
        if (node && window.Plotly) {
          Plotly.downloadImage(node, { format: "png", width: 1100, height: 600, filename: `veristat-chart-${cardId}` });
          showToast("Chart PNG exported", "success");
        }
      }, 150);
    });
  }

  stream.appendChild(card);

  if (scroll) {
    card.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

async function submitQuestion(rawQuestion) {
  const question = (rawQuestion || "").trim();
  if (!question || !state.datasetId) return;

  el("welcomeState").classList.add("hidden");
  const stream = el("chatStream");
  const input = el("questionInput");
  const sendBtn = el("sendBtn");

  const userBubble = document.createElement("div");
  userBubble.className = "user-bubble";
  userBubble.textContent = question;
  stream.appendChild(userBubble);

  const loader = document.createElement("div");
  loader.className = "loading-card";
  loader.innerHTML = `<div class="spinner"></div><div><div id="loadTitle">Selecting the right statistical method…</div><div class="loading-sub">Running exact calculations &amp; assumption checks in Python</div></div>`;
  stream.appendChild(loader);
  stream.scrollTop = stream.scrollHeight;

  const stages = [
    "Selecting the right statistical method…",
    "Executing exact Python calculations…",
    "Checking statistical assumptions & building chart…",
  ];
  let stageIdx = 0;
  const stageTimer = setInterval(() => {
    stageIdx = Math.min(stageIdx + 1, stages.length - 1);
    const lt = loader.querySelector("#loadTitle");
    if (lt) lt.textContent = stages[stageIdx];
  }, 650);

  input.value = "";
  input.style.height = "auto";
  sendBtn.disabled = true;

  try {
    const alpha = parseFloat(el("alphaSelect").value || "0.05");
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_id: state.datasetId,
        question,
        alpha,
        conversation_id: state.conversationId,
      }),
    });
    const rawText = await res.text();
    let data = {};
    try {
      data = JSON.parse(rawText);
    } catch {
      throw new Error(rawText.slice(0, 180) || `Server returned status ${res.status}`);
    }
    clearInterval(stageTimer);
    loader.remove();
    if (!res.ok) throw new Error(data.detail || "Analysis failed.");

    if (data.conversation_id) {
      state.conversationId = data.conversation_id;
      loadChatHistory();
    }
    appendReportCard(data);
  } catch (err) {
    clearInterval(stageTimer);
    loader.innerHTML = `<span style="color:var(--red);">⚠ Error: ${escapeHtml(err.message)}</span>`;
    showToast(err.message, "error", 4000);
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

function openPreviewModal() {
  if (!state.profile) return;
  el("previewTitle").textContent = `${state.profile.filename} — Preview (first 10 of ${state.profile.row_count.toLocaleString()} rows)`;
  const cols = state.profile.columns.map((c) => c.name);
  const rows = state.profile.preview_rows.map((r) => cols.map((c) => r[c] ?? ""));
  el("previewTableWrap").innerHTML = renderTable({ headers: cols, rows });
  el("previewModal").classList.remove("hidden");
}

function bindDropzone(dzEl) {
  if (!dzEl) return;
  dzEl.addEventListener("dragover", (e) => {
    e.preventDefault();
    dzEl.classList.add("dragover");
  });
  dzEl.addEventListener("dragleave", () => dzEl.classList.remove("dragover"));
  dzEl.addEventListener("drop", (e) => {
    e.preventDefault();
    dzEl.classList.remove("dragover");
    handleFileUpload(e.dataTransfer.files[0]);
  });
}

function wireEvents() {
  el("datasetSelect").addEventListener("change", (e) =>
    loadDatasetProfile(e.target.value, { showReady: true, resetChat: true })
  );
  el("sheetSelect").addEventListener("change", (e) => handleSheetSwitch(e.target.value));
  el("deleteDsBtn").addEventListener("click", handleDeleteDataset);
  el("fileInput").addEventListener("change", (e) => handleFileUpload(e.target.files[0]));
  el("heroBrowseBtn").addEventListener("click", () => el("fileInput").click());
  el("topUploadBtn").addEventListener("click", () => el("fileInput").click());
  el("readySwapBtn").addEventListener("click", () => el("fileInput").click());
  el("useSampleBtn").addEventListener("click", () => {
    if (state.datasetId) renderReadyPanel(state.profile);
  });

  bindDropzone(el("dropzone"));
  bindDropzone(el("heroDropzone"));

  // Sidebar collapse (desktop) & drawer (mobile)
  el("sidebarToggleBtn").addEventListener("click", () => {
    if (window.innerWidth <= 960) {
      el("appShell").classList.toggle("mobile-drawer-open");
    } else {
      el("appShell").classList.toggle("sidebar-collapsed");
      resizeAllCharts();
    }
  });
  el("sidebarCloseBtn").addEventListener("click", closeMobileDrawer);
  el("sidebarScrim").addEventListener("click", closeMobileDrawer);

  // Dark / Light mode toggle
  el("themeToggleBtn").addEventListener("click", () => {
    applyTheme(getTheme() === "dark" ? "light" : "dark");
  });

  // Search filters
  el("historySearchInput").addEventListener("input", (e) => renderChatHistoryList(e.target.value));
  el("columnSearchInput").addEventListener("input", (e) => renderColumnList(e.target.value));

  // Scroll-to-latest floating button
  const stream = el("chatStream");
  const scrollBtn = el("scrollBottomBtn");
  const syncScrollBtn = () => {
    if (!stream || !scrollBtn) return;
    const distanceFromBottom = stream.scrollHeight - stream.scrollTop - stream.clientHeight;
    scrollBtn.classList.toggle("hidden", distanceFromBottom < 140);
  };
  stream?.addEventListener("scroll", syncScrollBtn, { passive: true });
  scrollBtn?.addEventListener("click", () => {
    stream.scrollTo({ top: stream.scrollHeight, behavior: "smooth" });
  });
  window.addEventListener("resize", syncScrollBtn);

  // Composer
  const input = el("questionInput");
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      el("chatForm").requestSubmit();
    }
  });

  // Global keyboard shortcuts (Ctrl+K focus input, Esc close modals)
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      input.focus();
    }
    if (e.key === "Escape") {
      document.querySelectorAll(".modal:not(.hidden)").forEach((m) => m.classList.add("hidden"));
      closeMobileDrawer();
    }
  });

  el("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuestion(input.value);
  });

  el("clearChatBtn").addEventListener("click", () => {
    clearChatMessages();
    if (state.profile) renderReadyPanel(state.profile);
  });

  el("previewBtn").addEventListener("click", openPreviewModal);
  el("readyPreviewBtn").addEventListener("click", openPreviewModal);
  el("askQuestionsBtn").addEventListener("click", () => {
    const target = el("askQuestionsSection");
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    setTimeout(() => el("questionInput").focus(), 350);
  });
  el("settingsBtn").addEventListener("click", () => el("settingsModal").classList.remove("hidden"));

  // Sidebar tabs
  el("tabHistoryBtn").addEventListener("click", () => setSidebarTab("history"));
  el("tabColumnsBtn").addEventListener("click", () => setSidebarTab("columns"));

  // Auth controls
  el("authTopBtn").addEventListener("click", () => {
    if (state.user) {
      setSidebarTab("history");
      if (window.innerWidth <= 960) el("appShell").classList.add("mobile-drawer-open");
    } else {
      openAuthModal("login");
    }
  });
  el("sidebarSignInBtn").addEventListener("click", () => openAuthModal("login"));
  el("authTabLogin").addEventListener("click", () => setAuthMode("login"));
  el("authTabRegister").addEventListener("click", () => setAuthMode("register"));

  el("authForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = el("authError");
    errEl.classList.add("hidden");
    const endpoint = state.authMode === "register" ? "/api/auth/register" : "/api/auth/login";
    const body = {
      email: el("authEmailInput").value.trim(),
      password: el("authPasswordInput").value,
    };
    if (state.authMode === "register") body.name = el("authNameInput").value.trim();

    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) {
      errEl.textContent = data.detail || "Authentication failed.";
      errEl.classList.remove("hidden");
      return;
    }
    state.user = data.user;
    el("authPasswordInput").value = "";
    el("authModal").classList.add("hidden");
    updateAuthUI();
    setSidebarTab("history");
    await loadChatHistory();
    showToast(`Welcome, ${data.user.name.split(" ")[0]}!`, "success");
  });

  el("signOutBtn").addEventListener("click", async () => {
    await fetch("/api/auth/logout", { method: "POST" });
    state.user = null;
    state.conversationId = null;
    updateAuthUI();
    showToast("Signed out", "info");
  });

  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => el(btn.dataset.close).classList.add("hidden"));
  });

  el("aiProviderSelect")?.addEventListener("change", (e) => {
    const prov = e.target.value;
    el("baseUrlWrap")?.classList.toggle("hidden", prov !== "custom");
    if (prov === "gemini") el("modelInput").value = "gemini-2.0-flash";
    else if (prov === "openai") el("modelInput").value = "gpt-4o-mini";
    else if (prov === "custom") el("modelInput").value = "llama-3.3-70b-versatile";
  });

  el("saveSettingsBtn").addEventListener("click", async () => {
    const provider = el("aiProviderSelect")?.value || "openai";
    const apiKey = el("apiKeyInput").value.trim();
    const model = el("modelInput").value.trim();
    const baseUrl = el("baseUrlInput")?.value.trim() || null;
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider,
        api_key: apiKey || null,
        model: model || null,
        base_url: baseUrl,
      }),
    });
    const data = await res.json();
    el("settingsFeedback").textContent = data.ai_configured
      ? `Connected to ${String(data.ai_provider).toUpperCase()} (${data.ai_model}). Every question now runs through AI + Python!`
      : "Using built-in Rule Engine (enter an API key to activate full AI Q&A).";
    await fetchStatus();
    showToast(data.ai_configured ? `AI connected (${data.ai_model})` : "Settings saved", "success");
  });
}

(async function init() {
  const savedTheme = localStorage.getItem("statpilot_theme") || "light";
  applyTheme(savedTheme);
  wireEvents();
  await fetchStatus();
  await fetchCurrentUser();
  await loadDatasetList(null, false);
})();
