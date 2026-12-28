/**
 * Phish360 — Extension Popup Script
 */

const API_BASE = "http://127.0.0.1:8000";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

async function getConfig() {
  const data = await chrome.storage.local.get("config");
  return data.config || { enabled: true };
}

async function setConfig(partial) {
  const current = await getConfig();
  const updated = { ...current, ...partial };
  await chrome.storage.local.set({ config: updated });
  return updated;
}

async function getHistory() {
  const data = await chrome.storage.local.get("history");
  return data.history || [];
}

async function checkBackend() {
  try {
    const r = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(2000) });
    return r.ok;
  } catch {
    return false;
  }
}

function extractDomain(url) {
  try {
    return new URL(url).hostname;
  } catch {
    return url;
  }
}

function probColour(prob) {
  if (prob >= 0.75) return "#ef4444";
  if (prob >= 0.45) return "#f97316";
  return "#22c55e";
}

// ---------------------------------------------------------------------------
// Render result for current tab
// ---------------------------------------------------------------------------

async function renderCurrentTab() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tabs.length) return;
  const tab = tabs[0];
  const url = tab.url || "";

  const history = await getHistory();
  const record = history.find(r => r.url === url || r.url?.startsWith(url.split("?")[0]));

  const card   = document.getElementById("resultCard");
  const label  = document.getElementById("resultLabel");
  const urlEl  = document.getElementById("resultUrl");
  const meta   = document.getElementById("resultMeta");
  const probC  = document.getElementById("probBarContainer");
  const probT  = document.getElementById("probText");
  const probF  = document.getElementById("probBarFill");

  if (!record) {
    card.className  = "result-card unknown";
    label.className = "result-label unknown";
    label.textContent = "⚪ Not analysed";
    urlEl.textContent = url ? extractDomain(url) : "Navigate to a monitored page.";
    meta.innerHTML  = "";
    probC.style.display = "none";
    return;
  }

  const pred  = record.prediction;
  const risk  = record.riskLevel || "unknown";
  const prob  = record.probability ?? 0;
  const model = record.modelUsed || "?";

  card.className = `result-card ${pred === "phishing" ? "phishing" : pred === "legitimate" ? "legitimate" : "unknown"}`;

  const icons = { phishing: "🚨", legitimate: "✅", insufficient_data: "⚠️" };
  const labels = { phishing: "PHISHING DETECTED", legitimate: "Legitimate", insufficient_data: "Insufficient data" };
  label.className = `result-label ${pred === "phishing" ? "phishing" : pred === "legitimate" ? "legitimate" : "unknown"}`;
  label.textContent = `${icons[pred] || "?"} ${labels[pred] || pred.toUpperCase()}`;
  urlEl.textContent = extractDomain(url);

  meta.innerHTML = `
    <span class="badge risk-${risk}">${risk.toUpperCase()}</span>
    <span class="badge model">${model.replace(/_/g, " ")}</span>
  `;

  probC.style.display = "block";
  probT.textContent   = `${(prob * 100).toFixed(1)}%`;
  probF.style.width   = `${Math.round(prob * 100)}%`;
  probF.style.background = probColour(prob);
}


// ---------------------------------------------------------------------------
// Render history list
// ---------------------------------------------------------------------------

async function renderHistory() {
  const history = await getHistory();
  const list = document.getElementById("historyList");

  if (!history.length) {
    list.innerHTML = '<div style="padding:12px 16px;color:#94a3b8;font-size:12px;">No analyses yet.</div>';
    return;
  }

  list.innerHTML = history.slice(0, 10).map(r => {
    const pred  = r.prediction;
    const prob  = r.probability ?? 0;
    const icon  = pred === "phishing" ? "🚨" : pred === "legitimate" ? "✅" : "⚪";
    const url   = r.url || "";
    const short = url.replace(/^https?:\/\//, "").substring(0, 45);

    return `
      <div class="history-item">
        <span class="history-icon">${icon}</span>
        <span class="history-url" title="${url}">${short}</span>
        <span class="history-prob ${pred}">${(prob * 100).toFixed(0)}%</span>
      </div>
    `;
  }).join("");
}


// ---------------------------------------------------------------------------
// Backend status
// ---------------------------------------------------------------------------

async function updateBackendStatus() {
  const ok  = await checkBackend();
  const dot = document.getElementById("backendDot");
  const lbl = document.getElementById("backendStatus");

  dot.className = `status-dot ${ok ? "online" : "offline"}`;
  lbl.textContent = ok ? "Backend online" : "Backend offline — start API server";
}


// ---------------------------------------------------------------------------
// Monitoring toggle
// ---------------------------------------------------------------------------

document.getElementById("monitoringToggle").addEventListener("change", async (e) => {
  await setConfig({ enabled: e.target.checked });
});

async function initToggle() {
  const config = await getConfig();
  document.getElementById("monitoringToggle").checked = !!config.enabled;
}


// ---------------------------------------------------------------------------
// Footer links
// ---------------------------------------------------------------------------

document.getElementById("openDashboard").addEventListener("click", (e) => {
  e.preventDefault();
  chrome.tabs.create({ url: "http://localhost:8501" });
});

document.getElementById("openOptions").addEventListener("click", (e) => {
  e.preventDefault();
  chrome.tabs.create({ url: "options.html" });
});


// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

(async () => {
  await Promise.all([
    updateBackendStatus(),
    renderCurrentTab(),
    renderHistory(),
    initToggle(),
  ]);
})();
