const state = {
  models: [],
  filter: "",
  selectedId: null,
  activeTab: "overview",
  chats: {}, // { [modelId]: Array<{ role, text, prediction?, probabilities?, latency_ms? }> }
};

const els = {
  modelList: document.getElementById("model-list"),
  modelCount: document.getElementById("model-count"),
  registryStatus: document.getElementById("registry-status"),
  modelSearch: document.getElementById("model-search"),
  refreshBtn: document.getElementById("refresh-btn"),
  mainPanel: document.getElementById("main-panel"),
  chatSubtitle: document.getElementById("chat-subtitle"),
  chatMessages: document.getElementById("chat-messages"),
  chatForm: document.getElementById("chat-form"),
  chatInput: document.getElementById("chat-input"),
  sendBtn: document.getElementById("send-btn"),
  fillExampleBtn: document.getElementById("fill-example-btn"),
};

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getSelectedModel() {
  return state.models.find((m) => m.model_id === state.selectedId) || null;
}

function buildSampleInput(model) {
  if (model.sample_input && Object.keys(model.sample_input).length > 0) {
    return model.sample_input;
  }
  const sample = {};
  for (const feat of model.features) {
    if (feat.example !== null && feat.example !== undefined) sample[feat.name] = feat.example;
    else if (feat.default !== null && feat.default !== undefined) sample[feat.name] = feat.default;
    else if (feat.choices && feat.choices.length > 0) sample[feat.name] = feat.choices[0];
    else if (feat.type === "integer") sample[feat.name] = feat.min ?? 1;
    else if (feat.type === "number") sample[feat.name] = feat.min ?? 0.5;
    else if (feat.type === "boolean") sample[feat.name] = true;
    else sample[feat.name] = "value";
  }
  return sample;
}

function renderSidebar() {
  const query = state.filter.trim().toLowerCase();
  const filtered = state.models.filter(
    (m) =>
      m.name.toLowerCase().includes(query) ||
      m.model_id.toLowerCase().includes(query) ||
      m.task.toLowerCase().includes(query)
  );

  els.modelCount.textContent = String(state.models.length);
  els.registryStatus.textContent =
    state.models.length === 0 ? "Empty registry" : `${state.models.length} active`;

  if (state.models.length === 0) {
    els.modelList.innerHTML = `<div class="sidebar-empty">No models found in <code>/models</code> yet.</div>`;
    return;
  }

  if (filtered.length === 0) {
    els.modelList.innerHTML = `<div class="sidebar-empty">No matching models.</div>`;
    return;
  }

  els.modelList.innerHTML = filtered
    .map(
      (m) => `
      <button type="button" class="model-item ${m.model_id === state.selectedId ? "active" : ""}" data-id="${escapeHtml(m.model_id)}">
        <div class="model-item-title">
          <span>${escapeHtml(m.name)}</span>
          <span class="version-pill tabular-num">${escapeHtml(m.version)}</span>
        </div>
        <div class="model-item-meta">${escapeHtml(m.task)} · ${escapeHtml(m.features.length)} features</div>
      </button>`
    )
    .join("");
}

function renderEmptyState() {
  els.mainPanel.innerHTML = `
    <div class="empty-state">
      <span class="badge">v0.1 Empty-State Foundation</span>
      <h1>Drop a trained pipeline into <code>/models</code></h1>
      <p class="muted">
        Kerno turns any Scikit-learn <code>.joblib</code> pipeline and <code>model_spec.json</code> pair
        into a self-documented model card with live chat inference—zero backend or UI hardcoding required.
      </p>
      <pre class="code-block"><code>from backend.exporter import export

export(
    pipeline=trained_pipeline,
    model_id="churn_v1",
    name="Customer Churn Classifier",
    task="classification",
    features=[
        {"name": "tenure_months", "type": "integer", "example": 14},
        {"name": "monthly_spend", "type": "number", "example": 79.5},
    ],
    metrics={"roc_auc": 0.91, "f1": 0.86},
)</code></pre>
      <p class="muted" style="margin-top: 16px;">
        After exporting or dropping files into <code>kerno/models/</code>, click <strong>↻</strong> in the sidebar to reload.
      </p>
    </div>`;
}

function renderTabContent(model) {
  if (state.activeTab === "features") {
    const rows = model.features
      .map(
        (f) => `
        <tr>
          <td><code>${escapeHtml(f.name)}</code></td>
          <td>${escapeHtml(f.type)}</td>
          <td>${f.required ? "Yes" : "No"}</td>
          <td class="muted">${escapeHtml(f.description || "—")}</td>
          <td class="tabular-num">${escapeHtml(f.example ?? f.default ?? "—")}</td>
        </tr>`
      )
      .join("");
    return `
      <div class="card">
        <table class="schema-table">
          <thead><tr><th>Feature</th><th>Type</th><th>Required</th><th>Description</th><th>Example</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
  }

  if (state.activeTab === "api") {
    const sampleJson = JSON.stringify({ inputs: buildSampleInput(model) }, null, 2);
    return `
      <div class="card">
        <p class="muted">POST <code>/predict/${escapeHtml(model.model_id)}</code></p>
        <pre class="code-block"><code>curl -X POST http://127.0.0.1:8000/predict/${escapeHtml(model.model_id)} \\
  -H "Content-Type: application/json" \\
  -d '${escapeHtml(sampleJson)}'</code></pre>
      </div>`;
  }

  return `
    <div class="card">
      <p>${escapeHtml(model.description || "No description provided in model_spec.json.")}</p>
      <p class="muted" style="margin-top: 12px;">
        Framework: <strong>${escapeHtml(model.framework)}</strong>
        ${model.author ? ` · Author: <strong>${escapeHtml(model.author)}</strong>` : ""}
      </p>
    </div>`;
}

function renderMainPanel() {
  const model = getSelectedModel();
  if (!model) {
    renderEmptyState();
    return;
  }

  const metricEntries = Object.entries(model.metrics || {});
  const metricsHtml = metricEntries.length
    ? `<div class="metrics-grid">${metricEntries
        .map(
          ([k, v]) => `
          <div class="metric-card">
            <div class="metric-label">${escapeHtml(k)}</div>
            <div class="metric-value tabular-num">${escapeHtml(v)}</div>
          </div>`
        )
        .join("")}</div>`
    : "";

  const tagsHtml = (model.tags || []).map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join("");

  els.mainPanel.innerHTML = `
    <div class="model-header">
      <div>
        <span class="badge">${escapeHtml(model.task)}</span>
        <h1>${escapeHtml(model.name)}</h1>
        <p class="muted">ID: <code>${escapeHtml(model.model_id)}</code> · Version ${escapeHtml(model.version)}</p>
        ${tagsHtml ? `<div class="tag-row">${tagsHtml}</div>` : ""}
      </div>
    </div>
    ${metricsHtml}
    <div class="tabs" role="tablist">
      <button type="button" class="tab-btn ${state.activeTab === "overview" ? "active" : ""}" data-tab="overview">Overview</button>
      <button type="button" class="tab-btn ${state.activeTab === "features" ? "active" : ""}" data-tab="features">Features (${model.features.length})</button>
      <button type="button" class="tab-btn ${state.activeTab === "api" ? "active" : ""}" data-tab="api">API &amp; Example</button>
    </div>
    ${renderTabContent(model)}`;
}

function renderChat() {
  const model = getSelectedModel();
  const enabled = Boolean(model);
  els.chatInput.disabled = !enabled;
  els.sendBtn.disabled = !enabled;
  els.fillExampleBtn.disabled = !enabled;

  if (!model) {
    els.chatSubtitle.textContent = "Select a model to run live predictions";
    els.chatInput.placeholder = "Select a model first...";
    els.chatMessages.innerHTML = `<div class="chat-empty">No active model. Drop a model into <code>/models</code> to start predicting.</div>`;
    return;
  }

  els.chatSubtitle.textContent = `${model.name} (${model.model_id})`;
  els.chatInput.placeholder = `e.g. ${model.features.map((f) => `${f.name}=${f.example ?? 0}`).join(", ")}`;

  const history = state.chats[model.model_id] || [];
  if (history.length === 0) {
    els.chatMessages.innerHTML = `<div class="chat-empty">Send feature values as JSON, <code>key=value</code>, or click <strong>Fill Example</strong>.</div>`;
    return;
  }

  els.chatMessages.innerHTML = history
    .map((msg) => {
      if (msg.role === "user") {
        return `<div class="bubble user"><code>${escapeHtml(msg.text)}</code></div>`;
      }
      if (msg.role === "error") {
        return `<div class="bubble error">${escapeHtml(msg.text)}</div>`;
      }
      const probs = msg.probabilities
        ? Object.entries(msg.probabilities)
            .map(([cls, p]) => `<div class="prob-row"><span>${escapeHtml(cls)}</span><span class="tabular-num">${(p * 100).toFixed(1)}%</span></div>`)
            .join("")
        : "";
      return `
        <div class="bubble assistant">
          <div class="muted" style="font-size:11px;">Prediction · <span class="tabular-num">${escapeHtml(msg.latency_ms)} ms</span></div>
          <div class="pred-value tabular-num">${escapeHtml(msg.prediction)}</div>
          ${probs}
        </div>`;
    })
    .join("");
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
}

function renderAll() {
  renderSidebar();
  renderMainPanel();
  renderChat();
}

async function fetchModels() {
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    state.models = data.models || [];
    if (!getSelectedModel()) {
      state.selectedId = state.models[0]?.model_id || null;
    }
  } catch (err) {
    console.error("Failed to fetch models:", err);
  }
  renderAll();
}

async function submitPrediction(rawText) {
  const model = getSelectedModel();
  if (!model || !rawText.trim()) return;

  const history = (state.chats[model.model_id] = state.chats[model.model_id] || []);
  history.push({ role: "user", text: rawText.trim() });
  renderChat();

  try {
    const res = await fetch(`/predict/${encodeURIComponent(model.model_id)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: rawText.trim() }),
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      history.push({ role: "error", text: data?.error?.message || "Prediction failed." });
    } else {
      history.push({
        role: "assistant",
        prediction: data.prediction,
        probabilities: data.probabilities,
        latency_ms: data.latency_ms,
      });
    }
  } catch (err) {
    history.push({ role: "error", text: "Network error reaching /predict endpoint." });
  }
  renderChat();
}

els.modelSearch.addEventListener("input", (e) => {
  state.filter = e.target.value;
  renderSidebar();
});

els.refreshBtn.addEventListener("click", fetchModels);

els.modelList.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-id]");
  if (!btn) return;
  state.selectedId = btn.dataset.id;
  state.activeTab = "overview";
  renderAll();
});

els.mainPanel.addEventListener("click", (e) => {
  const tabBtn = e.target.closest("[data-tab]");
  if (!tabBtn) return;
  state.activeTab = tabBtn.dataset.tab;
  renderMainPanel();
});

els.fillExampleBtn.addEventListener("click", () => {
  const model = getSelectedModel();
  if (!model) return;
  els.chatInput.value = JSON.stringify(buildSampleInput(model));
  els.chatInput.focus();
});

els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = els.chatInput.value;
  if (!text.trim()) return;
  els.chatInput.value = "";
  submitPrediction(text);
});

els.chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    els.chatForm.requestSubmit();
  }
});

fetchModels();
