"""
Phish360 — Monitoring Dashboard (Streamlit)

Run with:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import base64
import json
import time
from datetime import datetime
from typing import Dict, List, Optional

import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Phish360 — Monitoring Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def api_get(path: str, default=None):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return default


def api_post(path: str, data: dict, timeout: int = 300):
    try:
        r = requests.post(f"{API_BASE}{path}", json=data, timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to backend. Is the API server running?"
    except requests.exceptions.Timeout:
        return None, (
            "Backend timed out. The first analysis loads the models "
            "(RoBERTa, ResNet50, and the late-fusion bundle) and can take a "
            "while — please try again."
        )
    except Exception as e:
        return None, str(e)


def api_put(path: str, data: dict):
    try:
        r = requests.put(f"{API_BASE}{path}", json=data, timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def check_backend() -> bool:
    health = api_get("/health")
    return health is not None and health.get("status") == "ok"


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def risk_badge(risk: str) -> str:
    colours = {"high": "🔴", "medium": "🟠", "low": "🟢", "unknown": "⚪"}
    return colours.get(risk.lower(), "⚪") + f" {risk.upper()}"


def prediction_badge(pred: str) -> str:
    if pred == "phishing":
        return "🚨 PHISHING"
    elif pred == "legitimate":
        return "✅ LEGITIMATE"
    elif pred == "insufficient_data":
        return "⚠️ INSUFFICIENT DATA"
    return "❓ UNKNOWN"


# ---------------------------------------------------------------------------
# Clipboard image paste component (Streamlit Custom Components v2)
# ---------------------------------------------------------------------------

_IMAGE_PASTE = st.components.v2.component(
    "phish360_image_paste",
    html="""
    <div id="zone" tabindex="0" role="button" aria-label="Paste screenshot">
      <div id="hint">Click here, then press Ctrl+V to paste a screenshot</div>
      <img id="preview" alt="" />
    </div>
    """,
    css="""
    #zone {
      border: 1px dashed var(--st-border-color, #cbd5e1);
      border-radius: 8px;
      padding: 14px;
      text-align: center;
      cursor: pointer;
      outline: none;
    }
    #zone:focus { border-color: var(--st-primary-color, #ff4b4b); }
    #hint { color: var(--st-text-color, #31333f); font-size: 0.85rem; }
    #preview { display: none; max-width: 100%; margin-top: 8px; border-radius: 6px; }
    """,
    js="""
    export default function (component) {
      const { parentElement, data, setStateValue, setTriggerValue } = component
      const zone = parentElement.querySelector("#zone")
      const hint = parentElement.querySelector("#hint")
      const preview = parentElement.querySelector("#preview")
      if (!zone || !hint || !preview) return

      const render = (b64) => {
        if (b64) {
          preview.src = "data:image/png;base64," + b64
          preview.style.display = "block"
          hint.textContent = "Screenshot pasted. Paste again to replace."
        } else {
          preview.removeAttribute("src")
          preview.style.display = "none"
        }
      }
      render(data && data.image_b64)

      const onPaste = (event) => {
        const items = (event.clipboardData && event.clipboardData.items) || []
        for (const item of items) {
          if (item.kind === "file" && item.type.startsWith("image/")) {
            const file = item.getAsFile()
            if (!file) continue
            const reader = new FileReader()
            reader.onload = () => {
              const url = String(reader.result || "")
              const b64 = url.includes(",") ? url.split(",")[1] : url
              setStateValue("image_b64", b64)
              setTriggerValue("pasted", b64)
            }
            reader.readAsDataURL(file)
            event.preventDefault()
            return
          }
        }
      }

      zone.addEventListener("paste", onPaste)
      zone.addEventListener("click", () => zone.focus())

      return () => {
        zone.removeEventListener("paste", onPaste)
      }
    }
    """,
)


def clipboard_image_paste(*, key: str):
    """Widget that captures a screenshot pasted with Ctrl+V and returns its base64."""
    state = st.session_state.get(key)
    current = state.get("image_b64", "") if isinstance(state, dict) else ""
    return _IMAGE_PASTE(
        key=key,
        data={"image_b64": current},
        on_image_b64_change=lambda: None,
        on_pasted_change=lambda: None,
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🎯 Phish360")
    st.caption("Multimodal Phishing Detection")
    st.divider()

    backend_ok = check_backend()
    if backend_ok:
        st.success("● Backend online", icon="✅")
    else:
        st.error("● Backend offline", icon="🔴")
        st.caption("Start: `python -m src.api`")

    st.divider()
    page = st.radio(
        "Navigation",
        ["🔍 Analyse URL", "📊 Dashboard", "📋 History", "⚙️ Configuration"],
        label_visibility="collapsed",
    )

    st.divider()
    if st.button("🔄 Refresh", width="stretch"):
        st.rerun()


# ---------------------------------------------------------------------------
# Page: Analyse URL
# ---------------------------------------------------------------------------

if page == "🔍 Analyse URL":
    st.title("🔍 Analyse URL")
    st.caption("Enter a URL to check for phishing indicators.")

    # Screenshot by clipboard paste (Ctrl+V). Mounted outside the form so a
    # paste immediately reruns the app and refreshes the preview.
    st.write("**Screenshot** — click the box and press Ctrl+V")
    pasted = clipboard_image_paste(key="screenshot_paste")

    with st.form("analyse_form"):
        url_input = st.text_input(
            "URL",
            placeholder="https://example.com/login",
            help="The full URL to analyse.",
        )
        html_input = st.text_area(
            "HTML content (optional)",
            placeholder="Paste the page HTML here...",
            height=120,
        )
        col1, col2 = st.columns(2)
        with col1:
            screenshot_file = st.file_uploader(
                "Or upload a screenshot file (optional)",
                type=["png", "jpg", "jpeg"],
                help="Alternative to Ctrl+V paste.",
            )
        with col2:
            force_model = st.selectbox(
                "Force model (optional)",
                ["auto", "early_fusion", "late_fusion_all",
                 "late_fusion_text_only", "late_fusion_image_only",
                 "late_fusion_metadata_only"],
                index=0,
            )

        submitted = st.form_submit_button("🎯 Analyse", type="primary", width="stretch")

    if submitted and url_input.strip():
        if not backend_ok:
            st.error("Backend is offline. Start the API server first.")
        else:
            # Prepare request
            request_data: Dict = {"url": url_input.strip()}
            if html_input.strip():
                request_data["html"] = html_input.strip()

            pasted_b64 = getattr(pasted, "image_b64", None)
            if pasted_b64:
                request_data["screenshot_b64"] = pasted_b64
            elif screenshot_file is not None:
                raw = screenshot_file.read()
                request_data["screenshot_b64"] = base64.b64encode(raw).decode()

            if force_model != "auto":
                request_data["force_model"] = force_model

            with st.spinner("Analysing…"):
                result, error = api_post("/analyse", request_data)

            if error:
                st.error(f"Request failed: {error}")
            elif result:
                st.divider()

                # Main result
                pred  = result.get("prediction", "unknown")
                risk  = result.get("risk_level", "unknown")
                prob  = result.get("calibrated_probability") or result.get("probability") or 0.0
                model = result.get("model_used", "unknown")
                mods  = result.get("modalities_used", [])

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Prediction", prediction_badge(pred))
                with col2:
                    st.metric("Risk Level", risk_badge(risk))
                with col3:
                    st.metric("Phishing Probability", f"{prob:.1%}")

                st.divider()
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Model used:**", model)
                    st.write("**Modalities used:**", ", ".join(mods) if mods else "—")
                with col2:
                    thr = result.get("threshold_used", 0.5)
                    st.write("**Decision threshold:**", f"{thr:.2f}")
                    ts = result.get("timestamp", "")
                    st.write("**Timestamp:**", ts[:19].replace("T", " ") if ts else "—")

                # Probability bar
                st.write("**Phishing probability gauge:**")
                colour = "🔴" if prob >= 0.75 else "🟠" if prob >= 0.45 else "🟢"
                st.progress(min(1.0, prob), text=f"{colour} {prob:.1%}")

                # Raw response
                with st.expander("Raw response"):
                    st.json(result)

    elif submitted:
        st.warning("Please enter a URL.")


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------

elif page == "📊 Dashboard":
    st.title("📊 Monitoring Dashboard")

    if not backend_ok:
        st.error("Backend is offline.")
        st.stop()

    stats = api_get("/stats", default={})
    if not stats:
        st.warning("No statistics available yet.")
        st.stop()

    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Analyses", stats.get("total_analyses", 0))
    col2.metric("Phishing Detected", stats.get("phishing_detected", 0),
                delta=f"{stats.get('phishing_rate', 0):.1%} rate")
    col3.metric("Legitimate", stats.get("legitimate_detected", 0))
    col4.metric("Flagged", stats.get("flagged", 0))

    st.divider()
    col1, col2 = st.columns(2)

    # Risk distribution
    with col1:
        st.subheader("Risk Distribution")
        rd = stats.get("risk_distribution", {})
        if rd and sum(rd.values()) > 0:
            import plotly.graph_objects as go

            labels = list(rd.keys())
            values = list(rd.values())
            colours = {"high": "#ef4444", "medium": "#f97316", "low": "#22c55e", "unknown": "#94a3b8"}
            fig = go.Figure(data=[go.Pie(
                labels=[l.upper() for l in labels],
                values=values,
                marker_colors=[colours.get(l, "#94a3b8") for l in labels],
                hole=0.4,
            )])
            fig.update_layout(height=300, margin=dict(t=0, b=0))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No data yet.")

    # Model usage
    with col2:
        st.subheader("Model Usage")
        mu = stats.get("model_usage", {})
        if mu:
            import plotly.express as px
            fig = px.bar(
                x=list(mu.keys()),
                y=list(mu.values()),
                labels={"x": "Model", "y": "Uses"},
                color=list(mu.keys()),
            )
            fig.update_layout(height=300, margin=dict(t=0, b=0), showlegend=False)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No data yet.")

    st.divider()
    # Recent phishing
    st.subheader("🚨 Recent Phishing Detections")
    recent = stats.get("recent_phishing", [])
    if recent:
        for r in recent:
            prob = r.get("calibrated_probability") or r.get("probability") or 0.0
            ts   = r.get("timestamp", "")[:19].replace("T", " ")
            st.warning(
                f"**{r['url'][:80]}**  |  {ts}  |  "
                f"Probability: {prob:.1%}  |  Risk: {r.get('risk_level','?').upper()}"
            )
    else:
        st.success("No phishing detected recently.")


# ---------------------------------------------------------------------------
# Page: History
# ---------------------------------------------------------------------------

elif page == "📋 History":
    st.title("📋 Analysis History")

    if not backend_ok:
        st.error("Backend is offline.")
        st.stop()

    history = api_get("/history?limit=200", default=[])

    if not history:
        st.info("No analyses recorded yet.")
        st.stop()

    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        filter_pred = st.selectbox(
            "Filter by prediction",
            ["all", "phishing", "legitimate", "insufficient_data"],
        )
    with col2:
        filter_risk = st.selectbox(
            "Filter by risk",
            ["all", "high", "medium", "low"],
        )
    with col3:
        if st.button("🗑️ Clear History", type="secondary"):
            try:
                requests.delete(f"{API_BASE}/history", timeout=5)
                st.rerun()
            except Exception:
                st.error("Failed to clear history.")

    # Apply filters
    filtered = history
    if filter_pred != "all":
        filtered = [r for r in filtered if r.get("prediction") == filter_pred]
    if filter_risk != "all":
        filtered = [r for r in filtered if r.get("risk_level") == filter_risk]

    st.caption(f"Showing {len(filtered)} of {len(history)} records")

    for record in filtered[:100]:
        pred  = record.get("prediction", "unknown")
        risk  = record.get("risk_level", "unknown")
        prob  = record.get("calibrated_probability") or record.get("probability") or 0.0
        url   = record.get("url", "")
        ts    = record.get("timestamp", "")[:19].replace("T", " ")
        mods  = ", ".join(record.get("modalities_used", []))
        model = record.get("model_used", "?")

        icon = "🚨" if pred == "phishing" else "✅" if pred == "legitimate" else "⚪"
        with st.expander(f"{icon} {url[:70]}  —  {ts}"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Prediction", pred.upper())
            c2.metric("Risk", risk.upper())
            c3.metric("Probability", f"{prob:.1%}")
            c4.metric("Model", model.replace("_", " ").title())
            st.write("**Modalities:**", mods or "—")
            st.write("**URL:**", url)


# ---------------------------------------------------------------------------
# Page: Configuration
# ---------------------------------------------------------------------------

elif page == "⚙️ Configuration":
    st.title("⚙️ Monitoring Configuration")

    if not backend_ok:
        st.error("Backend is offline.")
        st.stop()

    config = api_get("/config", default={})
    if not config:
        st.error("Could not load configuration.")
        st.stop()

    st.subheader("General Settings")
    enabled = st.toggle("Monitoring enabled", value=config.get("enabled", True))
    capture_screenshots = st.toggle(
        "Capture screenshots for analysis",
        value=config.get("capture_screenshots", True),
        help="If disabled, the image modality will not be used.",
    )
    alert_threshold = st.slider(
        "Alert threshold (phishing probability)",
        0.0, 1.0,
        value=float(config.get("alert_threshold", 0.5)),
        step=0.05,
        help="Analyses above this probability will be flagged as phishing.",
    )
    max_history = st.number_input(
        "Maximum history entries",
        min_value=10, max_value=10000,
        value=int(config.get("max_history_entries", 500)),
    )

    st.divider()
    st.subheader("Preferred Model")
    model_options = [
        "early_fusion", "late_fusion_all", "late_fusion_text_only",
        "late_fusion_image_only", "late_fusion_metadata_only"
    ]
    preferred_model = st.selectbox(
        "Default model",
        model_options,
        index=model_options.index(config.get("preferred_model", "early_fusion"))
        if config.get("preferred_model", "early_fusion") in model_options else 0,
    )

    st.divider()
    st.subheader("Domain Allowlists")
    monitored_raw = st.text_area(
        "Monitored domains (one per line)",
        value="\n".join(config.get("monitored_domains", [])),
        height=100,
        help="Only these domains will be analysed.",
    )
    excluded_raw = st.text_area(
        "Excluded domains (one per line)",
        value="\n".join(config.get("excluded_domains", [])),
        height=100,
        help="These domains will never be analysed.",
    )

    st.divider()
    if st.button("💾 Save Configuration", type="primary"):
        new_config = {
            "enabled":           enabled,
            "capture_screenshots": capture_screenshots,
            "alert_threshold":   alert_threshold,
            "max_history_entries": int(max_history),
            "preferred_model":   preferred_model,
            "monitored_domains": [d.strip() for d in monitored_raw.splitlines() if d.strip()],
            "excluded_domains":  [d.strip() for d in excluded_raw.splitlines() if d.strip()],
        }
        result = api_put("/config", new_config)
        if result:
            st.success("Configuration saved.")
        else:
            st.error("Failed to save configuration.")

    st.divider()
    st.subheader("ℹ️ System Information")
    health = api_get("/health", default={})
    st.write("**Backend status:**", health.get("status", "unknown"))
    st.write("**Backend URL:**", API_BASE)
    st.write("**Dashboard version:**", "1.0.0")
    st.caption(
        "Phish360 performs local analysis only. No data is sent to external servers "
        "unless you explicitly configure remote upload."
    )
