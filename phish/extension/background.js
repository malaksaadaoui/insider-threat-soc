/**
 * Phish360 — Background Service Worker (Manifest V3)
 *
 * Responsibilities:
 * - Listen for completed page navigations.
 * - Check whether the navigated domain is monitored and not excluded.
 * - Coordinate HTML and screenshot collection via the content script.
 * - Send the collected data to the local inference API.
 * - Update the extension badge and trigger notifications.
 * - Persist analysis history (capped) and configuration.
 */

import {
  DEFAULT_SENSITIVE_DOMAINS,
  DEFAULT_TRUSTED_DOMAINS,
  domainMatches,
} from "./blocklist.js";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const API_BASE       = "http://127.0.0.1:8000";
const ANALYSIS_DELAY = 800;    // ms to wait after navigation for page to settle
const MAX_HTML_CHARS = 20000;  // truncate HTML before sending (model only reads ~1KB of cleaned text)
const MAX_HISTORY    = 100;    // keep last N results in local storage
const DEDUPE_WINDOW  = 60000;  // skip re-analysing the same URL within this window (ms)
const JPEG_QUALITY   = 70;     // JPEG encodes far faster than PNG and is ~10x smaller

// Risk colours for the extension badge
const BADGE_COLOURS = {
  high:    "#ef4444",
  medium:  "#f97316",
  low:     "#22c55e",
  unknown: "#94a3b8",
};

// Best-effort in-memory guards (reset if the service worker restarts)
const _recentUrls = new Map();  // url -> timestamp of last successful analysis
const _inFlight   = new Set();  // tabIds currently being analysed
const _pendingNavigation = new Map(); // newest URL per tab while analysis is in flight
const _pendingActivation = new Map(); // URLs waiting for their tab to become active


// ---------------------------------------------------------------------------
// Default configuration
// ---------------------------------------------------------------------------

const DEFAULT_CONFIG = {
  enabled:            true,
  captureScreenshots: true,
  alertThreshold:     0.5,
  monitoredDomains:   [],
  excludedDomains:    [],
  sensitiveDomains:   DEFAULT_SENSITIVE_DOMAINS,
  preferredModel:     "auto",
};


// ---------------------------------------------------------------------------
// Storage helpers
// ---------------------------------------------------------------------------

async function getConfig() {
  const data = await chrome.storage.local.get("config");
  return { ...DEFAULT_CONFIG, ...(data.config || {}) };
}

async function getHistory() {
  const data = await chrome.storage.local.get("history");
  return data.history || [];
}

async function addHistory(record) {
  let history = await getHistory();
  history.unshift(record);
  if (history.length > MAX_HISTORY) history = history.slice(0, MAX_HISTORY);
  await chrome.storage.local.set({ history });
}


// ---------------------------------------------------------------------------
// Domain helpers
// ---------------------------------------------------------------------------

function extractRegisteredDomain(url) {
  try {
    const hostname = new URL(url).hostname;
    // Simple eTLD+1 extraction (handles .com, .co.uk common patterns)
    const parts = hostname.split(".");
    if (parts.length >= 2) return parts.slice(-2).join(".");
    return hostname;
  } catch {
    return "";
  }
}

function isDomainMonitored(hostname, config) {
  if (!config.enabled) return false;

  // Trusted, sensitive and excluded lists are always skipped. The trusted
  // list is built in (well-known legitimate brands that the model tends to
  // over-flag); the other two are user-editable. An entry covers its
  // subdomains (e.g. "whatsapp.com" also skips "web.whatsapp.com").
  const skipList = [
    ...DEFAULT_TRUSTED_DOMAINS,
    ...(config.excludedDomains || []),
    ...(config.sensitiveDomains || []),
  ];
  if (skipList.some(d => domainMatches(hostname, d))) return false;

  // If no allowlist is configured, monitor everything else.
  if (!(config.monitoredDomains || []).length) return true;
  return config.monitoredDomains.some(d => domainMatches(hostname, d));
}


// ---------------------------------------------------------------------------
// Navigation listener
// ---------------------------------------------------------------------------

// Full page loads
chrome.webNavigation.onCompleted.addListener((details) => {
  if (details.frameId === 0) handleNavigation(details.tabId, details.url);
});

// Single-page apps (pushState/replaceState) never fire onCompleted, so listen
// for history-state updates too — this is what makes "every page you open"
// actually covered.
chrome.webNavigation.onHistoryStateUpdated.addListener((details) => {
  if (details.frameId === 0) handleNavigation(details.tabId, details.url);
});

chrome.tabs.onActivated.addListener(({ tabId }) => {
  const url = _pendingActivation.get(tabId);
  if (!url) return;
  _pendingActivation.delete(tabId);
  handleNavigation(tabId, url);
});


async function handleNavigation(tabId, url) {
  // Only http(s) pages are analysable. This skips about:blank, chrome://,
  // chrome-extension://, edge://, file://, data:, view-source:, etc., which
  // previously produced meaningless "insufficient data" history rows.
  if (!url || !/^https?:\/\//i.test(url)) return;
  if (tabId < 0) return;

  let hostname = "";
  try {
    hostname = new URL(url).hostname;
  } catch {
    return;
  }

  const config = await getConfig();
  if (!isDomainMonitored(hostname, config)) {
    console.debug(`[Phish360] skipped ${hostname} (sensitive/excluded)`);
    return;
  }

  // captureVisibleTab can only capture the active tab in a window. Defer
  // background-tab navigations until the user actually opens that tab.
  if (config.captureScreenshots) {
    try {
      const tab = await chrome.tabs.get(tabId);
      if (tab.url !== url) return;
      if (!tab.active) {
        _pendingActivation.set(tabId, url);
        return;
      }
    } catch {
      return;
    }
  }

  // Skip URLs we analysed very recently (reloads, duplicate nav events).
  const last = _recentUrls.get(url);
  if (last && Date.now() - last < DEDUPE_WINDOW) return;

  // Keep the newest navigation if a previous request for this tab is running.
  if (_inFlight.has(tabId)) {
    _pendingNavigation.set(tabId, url);
    return;
  }

  _inFlight.add(tabId);
  const started = performance.now();
  try {
    await new Promise(r => setTimeout(r, ANALYSIS_DELAY));
    const ok = await analyseTab(tabId, url, config);
    if (ok) {
      _recentUrls.set(url, Date.now());
      pruneRecentUrls();
      console.debug(
        `[Phish360] analysed ${url} in ${Math.round(performance.now() - started)} ms`
      );
    }
  } catch (err) {
    console.error("[Phish360] Analysis error:", err);
  } finally {
    _inFlight.delete(tabId);
    const nextUrl = _pendingNavigation.get(tabId);
    if (nextUrl) {
      _pendingNavigation.delete(tabId);
      handleNavigation(tabId, nextUrl);
    }
  }
}


function pruneRecentUrls() {
  if (_recentUrls.size < 200) return;
  const now = Date.now();
  for (const [u, t] of _recentUrls) {
    if (now - t > DEDUPE_WINDOW) _recentUrls.delete(u);
  }
}


// ---------------------------------------------------------------------------
// Core analysis function
// ---------------------------------------------------------------------------

async function analyseTab(tabId, url, config) {
  let tabBefore;
  try {
    tabBefore = await chrome.tabs.get(tabId);
  } catch {
    return false;
  }
  if (tabBefore.url !== url) return false;
  if (config.captureScreenshots && !tabBefore.active) {
    _pendingActivation.set(tabId, url);
    return false;
  }

  // 1 & 2. Collect HTML and the screenshot concurrently — they are independent,
  //        so running them in parallel removes their combined wait time.
  const [html, screenshotB64] = await Promise.all([
    collectHtml(tabId),
    config.captureScreenshots
      ? captureScreenshot(tabBefore.windowId)
      : Promise.resolve(null),
  ]);

  // A tab switch or redirect during capture can otherwise pair one page's URL
  // with another page's screenshot. Fail closed rather than submit mismatched data.
  let tabAfter;
  try {
    tabAfter = await chrome.tabs.get(tabId);
  } catch {
    return false;
  }
  if (tabAfter.url !== url) return false;
  if (config.captureScreenshots && !tabAfter.active) {
    _pendingActivation.set(tabId, url);
    return false;
  }

  // 3. Build request
  const requestBody = { url };
  if (html)         requestBody.html            = html;
  if (screenshotB64) requestBody.screenshot_b64 = screenshotB64;
  if (config.preferredModel !== "auto") requestBody.force_model = config.preferredModel;

  // 4. Send to local API
  let result;
  try {
    const response = await fetch(`${API_BASE}/analyse`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(requestBody),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    result = await response.json();
  } catch (err) {
    console.warn("[Phish360] API unreachable:", err.message);
    return false;
  }

  // 5. Store result
  await addHistory({
    id:          crypto.randomUUID(),
    url,
    domain:      extractRegisteredDomain(url),
    timestamp:   new Date().toISOString(),
    prediction:  result.prediction,
    probability: result.calibrated_probability ?? result.probability ?? null,
    riskLevel:   result.risk_level,
    modelUsed:   result.model_used,
    tabId,
  });

  // 6. Update badge
  const prob = result.calibrated_probability ?? result.probability ?? 0;
  updateBadge(tabId, result.prediction, result.risk_level, prob, config.alertThreshold);

  // 7. Notify user if phishing detected above threshold
  if (result.prediction === "phishing" && prob >= config.alertThreshold) {
    chrome.notifications?.create(`phish360-${Date.now()}`, {
      type:    "basic",
      iconUrl: "icons/icon48.png",
      title:   "⚠️ Phishing Warning",
      message: `Potential phishing detected: ${url.substring(0, 60)}…\nProbability: ${(prob * 100).toFixed(1)}%`,
      priority: 2,
    });
  }

  return true;
}


// Collect the page HTML (truncated) — used by the background worker.
async function collectHtml(tabId) {
  try {
    const results = await chrome.scripting.executeScript({
      target: { tabId },
      func: () => document.documentElement.outerHTML,
    });
    return (results?.[0]?.result || "").substring(0, MAX_HTML_CHARS);
  } catch {
    return "";
  }
}


// Capture the visible tab as a base64 JPEG (faster to encode and much smaller
// than PNG). Returns null when the capture is not permitted.
async function captureScreenshot(windowId) {
  try {
    const dataUrl = await chrome.tabs.captureVisibleTab(windowId, {
      format:  "jpeg",
      quality: JPEG_QUALITY,
    });
    return dataUrl.replace(/^data:image\/\w+;base64,/, "");
  } catch {
    return null;
  }
}


// ---------------------------------------------------------------------------
// Badge management
// ---------------------------------------------------------------------------

function updateBadge(tabId, prediction, riskLevel, probability, threshold) {
  const colour = BADGE_COLOURS[riskLevel] || BADGE_COLOURS.unknown;
  const text   = prediction === "phishing"
    ? Math.round(probability * 100) + "%"
    : prediction === "legitimate" ? "✓" : "?";

  chrome.action.setBadgeBackgroundColor({ color: colour, tabId });
  chrome.action.setBadgeText({ text, tabId });
}

// Clear badge on tab closed
chrome.tabs.onRemoved.addListener((tabId) => {
  _pendingNavigation.delete(tabId);
  _pendingActivation.delete(tabId);
  chrome.action.setBadgeText({ text: "", tabId }).catch(() => {});
});
