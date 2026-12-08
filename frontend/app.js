const STORAGE_KEY = "kerno_api_base";
const getApiBase = () => (localStorage.getItem(STORAGE_KEY) || window.KERNO_API_BASE || "").replace(/\/$/, "");
const apiUrl = (path) => `${getApiBase()}${path}`;

const state = {
  models: [],
  selectedId: null,
  activeTab: "overview",
  lastPrediction: null,
  lastError: null,
};

const els = {
  modelList: document.getElementById("model-list"),
  mainPanel: document.getElementById("main-panel"),
  settingsBtn: document.getElementById("settings-btn"),
  settingsPopover: document.getElementById("settings-popover"),
  settingsRegistryStatus: document.getElementById("settings-registry-status"),
  apiBaseInput: document.getElementById("api-base-input"),
  saveApiBtn: document.getElementById("save-api-btn"),
  rescanBtn: document.getElementById("rescan-btn"),
  downloadBtn: document.getElementById("download-btn"),
  getAppBtn: document.getElementById("get-app-btn"),
  getAppModal: document.getElementById("get-app-modal"),
  copyCliBtn: document.getElementById("copy-cli-btn"),
  moreBtn: document.getElementById("more-btn"),
  moreMenu: document.getElementById("more-menu"),
  menuHealth: document.getElementById("menu-health"),
  healthDot: document.getElementById("health-dot"),
  menuCopyUrl: document.getElementById("menu-copy-url"),
  tabButtons: document.querySelectorAll(".tab-btn"),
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

function renderSidebar() {
  if (state.models.length === 0) {
    els.modelList.innerHTML = `<button type="button" class="coming-soon-pill" disabled>Coming Soon</button>`;
    return;
  }

  els.modelList.innerHTML = state.models
    .map(
      (m) => `
      <button type="button" class="model-item ${m.model_id === state.selectedId ? "active" : ""}" data-id="${escapeHtml(m.model_id)}">
        <span>${escapeHtml(m.name)}</span>
        <span class="tabular-num" style="font-size:12px;opacity:0.7;">${escapeHtml(m.version)}</span>
      </button>`
    )
    .join("");
}

function renderTabs() {
  els.tabButtons.forEach((btn) => {
    const isActive = btn.dataset.tab === state.activeTab;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  });
}

function renderMainContent() {
  const model = getSelectedModel();
  if (!model) {
    // Minimalist empty-state canvas matching the Figma specification
    els.mainPanel.innerHTML = "";
    return;
  }

  if (state.activeTab === "code") {
    const sample = JSON.stringify(
      { inputs: Object.fromEntries(model.features.map((f) => [f.name, f.example ?? f.default ?? 0])) },
      null,
      2
    );
    els.mainPanel.innerHTML = `
      <div class="model-shell">
        <div class="card">
          <p class="muted">Inference Endpoint: <code>POST /predict/${escapeHtml(model.model_id)}</code></p>
          <pre class="code-block"><code>curl -X POST http://127.0.0.1:8000/predict/${escapeHtml(model.model_id)} \\
  -H "Content-Type: application/json" \\
  -d '${escapeHtml(sample)}'</code></pre>
        </div>
      </div>`;
    return;
  }

  if (state.activeTab === "models") {
    const rows = state.models
      .map(
        (m) => `
        <div class="card" style="display:flex;justify-content:space-between;align-items:center;">
          <div>
            <strong>${escapeHtml(m.name)}</strong>
            <p class="muted"><code>${escapeHtml(m.model_id)}</code> · ${escapeHtml(m.task)} · ${m.features.length} features</p>
          </div>
          <span class="badge">${escapeHtml(m.version)}</span>
        </div>`
      )
      .join("");
    els.mainPanel.innerHTML = `<div class="model-shell">${rows}</div>`;
    return;
  }

  if (state.activeTab === "visualize") {
    const placeholder = model.features.map((f) => `${f.name}=${f.example ?? 0}`).join(", ");
    const resultHtml = state.lastError
      ? `<div class="predict-result" style="color:var(--error);">${escapeHtml(state.lastError)}</div>`
      : state.lastPrediction
      ? `<div class="predict-result">
           <div class="muted" style="font-size:12px;">Prediction · ${escapeHtml(state.lastPrediction.latency_ms)} ms</div>
           <div class="metric-value tabular-num">${escapeHtml(state.lastPrediction.prediction)}</div>
         </div>`
      : "";

    els.mainPanel.innerHTML = `
      <div class="model-shell">
        <div class="card">
          <h2 style="margin:0 0 8px;font-size:16px;">Live Inference</h2>
          <form id="predict-form" class="predict-form">
            <textarea id="predict-input" rows="3" placeholder="${escapeHtml(placeholder)}">${escapeHtml(placeholder)}</textarea>
            <div style="display:flex;justify-content:flex-end;">
              <button type="submit" class="download-pill">Run Prediction</button>
            </div>
          </form>
          ${resultHtml}
        </div>
      </div>`;

    document.getElementById("predict-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const message = document.getElementById("predict-input").value;
      await runPrediction(model.model_id, message);
    });
    return;
  }

  const metricCards = Object.entries(model.metrics || {})
    .map(
      ([k, v]) => `
      <div class="card">
        <div class="muted" style="font-size:11px;text-transform:uppercase;">${escapeHtml(k)}</div>
        <div class="metric-value tabular-num">${escapeHtml(v)}</div>
      </div>`
    )
    .join("");

  els.mainPanel.innerHTML = `
    <div class="model-shell">
      <div class="model-title-row">
        <span class="badge">${escapeHtml(model.task)}</span>
        <h1>${escapeHtml(model.name)}</h1>
        <p class="muted">${escapeHtml(model.description || "No description provided.")}</p>
      </div>
      ${metricCards ? `<div class="metrics-grid">${metricCards}</div>` : ""}
    </div>`;
}

function renderAll() {
  renderSidebar();
  renderTabs();
  renderMainContent();
}

async function fetchModels() {
  try {
    const res = await fetch(apiUrl("/api/models"));
    const data = await res.json();
    state.models = data.models || [];
    if (!getSelectedModel()) {
      state.selectedId = state.models[0]?.model_id || null;
    }
  } catch (err) {
    console.error("Failed to load models:", err);
  }
  renderAll();
}

async function runPrediction(modelId, message) {
  state.lastError = null;
  state.lastPrediction = null;
  try {
    const res = await fetch(apiUrl(`/predict/${encodeURIComponent(modelId)}`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      state.lastError = data?.error?.message || "Prediction failed.";
    } else {
      state.lastPrediction = data;
    }
  } catch (err) {
    state.lastError = "Network error reaching /predict.";
  }
  renderMainContent();
}

els.modelList.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-id]");
  if (!btn) return;
  state.selectedId = btn.dataset.id;
  state.lastPrediction = null;
  state.lastError = null;
  renderAll();
});

els.tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    state.activeTab = btn.dataset.tab;
    renderTabs();
    renderMainContent();
  });
});

function closeAllOverlays() {
  els.moreMenu.hidden = true;
  els.moreBtn.setAttribute("aria-expanded", "false");
  els.settingsPopover.hidden = true;
  els.getAppModal.hidden = true;
}

els.settingsBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const willOpen = els.settingsPopover.hidden;
  closeAllOverlays();
  if (willOpen) {
    els.settingsRegistryStatus.textContent = `${state.models.length} model${state.models.length === 1 ? "" : "s"}`;
    els.apiBaseInput.value = getApiBase();
    els.settingsPopover.hidden = false;
  }
});

els.saveApiBtn.addEventListener("click", () => {
  const val = els.apiBaseInput.value.trim().replace(/\/$/, "");
  if (val) localStorage.setItem(STORAGE_KEY, val);
  else localStorage.removeItem(STORAGE_KEY);
  fetchModels();
  closeAllOverlays();
});

els.rescanBtn.addEventListener("click", () => {
  fetchModels();
  closeAllOverlays();
});

els.moreBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const willOpen = els.moreMenu.hidden;
  closeAllOverlays();
  if (willOpen) {
    els.moreMenu.hidden = false;
    els.moreBtn.setAttribute("aria-expanded", "true");
  }
});

els.menuHealth.addEventListener("click", async () => {
  els.healthDot.className = "status-dot";
  try {
    const res = await fetch(apiUrl("/api/health"));
    els.healthDot.classList.add(res.ok ? "ok" : "err");
  } catch {
    els.healthDot.classList.add("err");
  }
});

els.menuCopyUrl.addEventListener("click", async () => {
  await navigator.clipboard?.writeText(window.location.href);
  els.menuCopyUrl.textContent = "Copied!";
  setTimeout(() => {
    els.menuCopyUrl.textContent = "Copy Link";
    closeAllOverlays();
  }, 900);
});

els.getAppBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  closeAllOverlays();
  els.getAppModal.hidden = false;
});

els.copyCliBtn.addEventListener("click", async () => {
  const cmd = "git clone https://github.com/parthongit89/Kerno.git\ncd Kerno\npip install -r requirements.txt\nuvicorn backend.main:app --reload";
  await navigator.clipboard?.writeText(cmd);
  els.copyCliBtn.textContent = "Copied!";
  setTimeout(() => {
    els.copyCliBtn.textContent = "Copy Commands";
  }, 1200);
});

document.querySelectorAll("[data-close]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById(btn.dataset.close).hidden = true;
  });
});

document.addEventListener("click", (e) => {
  if (!e.target.closest("#more-menu, #more-btn, #settings-popover, #settings-btn, .modal-card")) {
    closeAllOverlays();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeAllOverlays();
});

els.downloadBtn.addEventListener("click", () => {
  const model = getSelectedModel() || {
    model_id: "example_model_v1",
    name: "Example Classifier",
    version: "0.1.0",
    task: "classification",
    features: [{ name: "feature_1", type: "number", example: 1.0 }],
    metrics: { accuracy: 0.95 },
  };
  const blob = new Blob([JSON.stringify(model, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${model.model_id}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

fetchModels();
