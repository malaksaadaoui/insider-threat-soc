/**
 * Phish360 — Options page script
 */

import { DEFAULT_SENSITIVE_DOMAINS } from "./blocklist.js";

const DEFAULT_CONFIG = {
  enabled:            true,
  captureScreenshots: true,
  alertThreshold:     0.5,
  monitoredDomains:   [],
  excludedDomains:    [],
  sensitiveDomains:   DEFAULT_SENSITIVE_DOMAINS,
  preferredModel:     "auto",
  maxHistoryEntries:  100,
};

async function getConfig() {
  const data = await chrome.storage.local.get("config");
  return { ...DEFAULT_CONFIG, ...(data.config || {}) };
}

async function getHistory() {
  const data = await chrome.storage.local.get("history");
  return data.history || [];
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function formatTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return isNaN(d.getTime()) ? String(iso) : d.toLocaleString();
}

async function renderHistory() {
  const history = await getHistory();
  const listEl  = document.getElementById("historyList");
  const countEl = document.getElementById("historyCount");

  countEl.textContent = history.length
    ? `${history.length} entr${history.length === 1 ? "y" : "ies"}`
    : "";

  if (!history.length) {
    listEl.innerHTML = '<div class="history-empty">No analyses yet.</div>';
    return;
  }

  const rows = history.map(r => {
    const pred = r.prediction || "unknown";
    const cls  = pred === "phishing" ? "phishing"
               : pred === "legitimate" ? "legitimate" : "other";
    const prob = r.probability;
    const probTxt = (prob === null || prob === undefined)
      ? "—" : `${(prob * 100).toFixed(1)}%`;
    const risk = (r.riskLevel || "unknown").toLowerCase();
    const url  = r.url || r.domain || "";

    return `<div class="history-row">
      <span class="history-time">${escapeHtml(formatTime(r.timestamp))}</span>
      <span class="history-url" title="${escapeHtml(url)}">${escapeHtml(url)}</span>
      <span class="pill ${cls}">${escapeHtml(pred.replace(/_/g, " "))}</span>
      <span class="risk-${risk}">${escapeHtml(risk.toUpperCase())}</span>
      <span>${probTxt}</span>
    </div>`;
  }).join("");

  listEl.innerHTML =
    '<div class="history-row head"><span>Time</span><span>URL</span>' +
    '<span>Verdict</span><span>Risk</span><span>Prob</span></div>' + rows;
}

async function load() {
  const cfg = await getConfig();

  document.getElementById("enabled").checked            = !!cfg.enabled;
  document.getElementById("captureScreenshots").checked = !!cfg.captureScreenshots;
  document.getElementById("alertThreshold").value       = cfg.alertThreshold;
  document.getElementById("thresholdLabel").textContent = cfg.alertThreshold.toFixed(2);
  document.getElementById("monitoredDomains").value     = (cfg.monitoredDomains || []).join("\n");
  document.getElementById("excludedDomains").value      = (cfg.excludedDomains  || []).join("\n");
  document.getElementById("sensitiveDomains").value     = (cfg.sensitiveDomains || []).join("\n");
  document.getElementById("maxHistory").value           = cfg.maxHistoryEntries || 100;

  const modelSel = document.getElementById("preferredModel");
  const modelVal = cfg.preferredModel || "auto";
  for (const opt of modelSel.options) {
    if (opt.value === modelVal) { opt.selected = true; break; }
  }
}

document.getElementById("saveBtn").addEventListener("click", async () => {
  const lines = s => s.split("\n").map(l => l.trim()).filter(Boolean);

  const newConfig = {
    enabled:            document.getElementById("enabled").checked,
    captureScreenshots: document.getElementById("captureScreenshots").checked,
    alertThreshold:     parseFloat(document.getElementById("alertThreshold").value),
    monitoredDomains:   lines(document.getElementById("monitoredDomains").value),
    excludedDomains:    lines(document.getElementById("excludedDomains").value),
    sensitiveDomains:   lines(document.getElementById("sensitiveDomains").value),
    preferredModel:     document.getElementById("preferredModel").value,
    maxHistoryEntries:  parseInt(document.getElementById("maxHistory").value, 10),
  };

  await chrome.storage.local.set({ config: newConfig });

  // Also push to backend if running
  try {
    await fetch("http://127.0.0.1:8000/config", {
      method:  "PUT",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({
        enabled:             newConfig.enabled,
        capture_screenshots: newConfig.captureScreenshots,
        alert_threshold:     newConfig.alertThreshold,
        monitored_domains:   newConfig.monitoredDomains,
        excluded_domains:    newConfig.excludedDomains,
        preferred_model:     newConfig.preferredModel === "auto"
                               ? "early_fusion"
                               : newConfig.preferredModel,
        max_history_entries: newConfig.maxHistoryEntries,
      }),
      signal: AbortSignal.timeout(2000),
    });
  } catch { /* backend may be offline */ }

  const status = document.getElementById("saveStatus");
  status.style.display = "inline";
  setTimeout(() => { status.style.display = "none"; }, 2000);
});

document.getElementById("restoreSensitiveBtn").addEventListener("click", () => {
  document.getElementById("sensitiveDomains").value = DEFAULT_SENSITIVE_DOMAINS.join("\n");
});

document.getElementById("clearHistoryBtn").addEventListener("click", async () => {
  await chrome.storage.local.set({ history: [] });
  try {
    await fetch("http://127.0.0.1:8000/history", {
      method: "DELETE",
      signal: AbortSignal.timeout(2000),
    });
  } catch { /* ignore */ }
  alert("History cleared.");
});

document.getElementById("refreshHistoryBtn").addEventListener("click", renderHistory);

// Keep the table live while the options page is open.
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === "local" && changes.history) renderHistory();
});

load();
renderHistory();
