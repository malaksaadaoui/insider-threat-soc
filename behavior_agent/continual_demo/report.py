"""reports/continual/DEMO.md from the demo outputs (registry, run summaries, gate reports, curation, manifests)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _f(x, d=4):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{d}g}"
    return str(x)


def _ci(c):
    return "–" if not c else f"[{c[0]:+.4g}, {c[1]:+.4g}]"


def gate_tables(rep: dict) -> list[str]:
    out = []
    for suite, mets in rep["metrics"].items():
        sz = mets.get("_sizes", {})
        out.append(f"\n**{suite}** ({sz.get('windows')} windows, {sz.get('normal_tokens')} normal tokens, "
                   f"{sz.get('malicious_tokens')} malicious tokens) - {'PASS' if rep['gate'][suite]['pass'] else 'FAIL'}: "
                   + "; ".join(rep["gate"][suite]["reasons"]))
        out.append("\n| metric | reference | candidate | delta | 95% CI of delta | relative |\n|---|---|---|---|---|---|")
        for k, v in mets.items():
            if k.startswith("_"):
                continue
            rel = v.get("rel_delta")
            out.append(f"| {k} | {_f(v['reference'])} | {_f(v['candidate'])} | {_f(v.get('delta'))} | {_ci(v.get('delta_ci'))} | "
                       f"{'–' if rel is None else f'{rel:+.2%}'} |")
    return out


def write(demo: Path) -> Path:
    reg = _j(demo / "registry.json"); log = _j(demo / "demo_log.json"); cfg = log["settings"]
    man_s = _j(demo / "suites" / "manifest.json")
    L = ["# Continual learning of the CYBERIA behaviour model - demonstration", "",
         "**Synthetic results: simulated Data Agent users. They show that the pipeline works end to end; they do NOT prove "
         "real-world performance.**", "",
         "Command: `python -m behavior_agent.continual_demo.demo --fresh` (outputs in `data/continual/demo/`, the real "
         "`data/continual/` registry is not touched).", "",
         "## Setup", "",
         "* Training company: 12 simulated users TR001-TR012 (seed 11), 2026-01-01 .. 2026-05-08. TR005 changes habits for good "
         "(new project, day 70); TR012 is a slow attacker (S4e: documents e-mailed to a personal address over several weeks, from day 40).",
         "* Evaluation users, never trained on (seed 23): stability EV001-EV003, plasticity EV004-EV005 (new project / travel "
         "shift in April-May), attack EV006-EV010 (S1, S2, S3, S4e, S5).",
         "* v1.0.0 = frozen base model calibrated on the verified clean baselines (first 30 days of each training user).",
         f"* Cycles: {', '.join(s['cycle'] for s in log['steps'])}; window {cfg['window_days']} days ending {cfg['quarantine_days']} days before "
         f"the cycle; last {cfg['calib_days']} days of the window = calibration only; replay {cfg['new_ratio']:.0%} new / "
         f"{1 - cfg['new_ratio']:.0%} anchors; LoRA r={cfg['lora_r']}, alpha={cfg['lora_alpha']}, dropout {cfg['lora_dropout']}, "
         f"targets {', '.join(cfg['lora_targets'])}; λ(L2 to previous) {cfg['l2_prev_lambda']}; lr {cfg['lr']}; shadow {cfg['shadow_days']} days.", "",
         "Suites:", "", "| suite | users | days | windows | scored tokens | malicious tokens |", "|---|---|---|---|---|---|"]
    for n, m in man_s.items():
        L.append(f"| {n} | {', '.join(m['users'])} | {m['days'][0]} .. {m['days'][1]} | {m['windows']} | {m['scored_tokens']} | {m['malicious_tokens']} |")
    for st in log["steps"]:
        s = st["summary"]
        L += ["", f"## Cycle {st['cycle']} -> candidate {s.get('version')}: **{s.get('decision')}**", ""]
        if s.get("status") != "done":
            L.append(f"Failed: {s.get('error')}"); continue
        p = s["params"]; c = s["curation"]; r = s["replay"]; t = s["training"]
        L += [f"* Window {c['window'][0]} .. {c['window'][1]} (training until {c['training_window'][1]}, calibration "
              f"{c['calibration_window'][0]} .. {c['calibration_window'][1]}); {c['training_days']} clean training user-days, "
              f"{c['calibration_days']} calibration user-days; effective user cap {c['effective_user_cap']:.1%}.",
              f"* Replay: {r['new_windows']} new + {r['anchor_windows']} anchor windows ({r['actual_new_ratio']:.0%} new); anchor sources {r['anchor_sources']}.",
              f"* Parameters: {p['lora_parameters']:,} trainable LoRA parameters / {p['base_parameters']:,} frozen base "
              f"parameters ({p['lora_parameters'] / p['base_parameters']:.1%}).",
              f"* Training: validation denoising loss {t['validation_loss_before']:.5f} -> {t['best_validation_loss']:.5f} "
              f"(best epoch {t['best_epoch']} of {t['epochs_run']}, {t['seconds']} s). Base weights verified bit-identical.", ""]
        cur = _j(Path(s["run_dir"]) / "curation.json")
        bad = {u: v for u, v in cur["per_user"].items() if v["excluded_alert"]}
        L.append("* Days excluded because the active version raised an alert: " +
                 ", ".join(f"{u} {v['excluded_alert']}" for u, v in sorted(bad.items())) + ".")
        rep = _j(s["gate_report"])
        L += ["", "Gate (each version with its own calibration on the same clean calibration window):"] + gate_tables(rep)
        if st.get("shadow_report"):
            a = st["shadow_report"]["alerts"]
            L += ["", f"Shadow ({cfg['shadow_days']} days): alerts active {a['active']}, candidate {a['candidate']} "
                      f"(both {a['both']}, only active {a['only_active']}, only candidate {a['only_candidate']}); then swapped in."]
    L += ["", "## Registry at the end", "", f"Active: **{reg['active']}**", "", "| version | status | parent | decision |", "|---|---|---|---|"]
    for v in sorted(reg["versions"], key=lambda x: tuple(map(int, x.split(".")))):
        r = reg["versions"][v]
        L.append(f"| {v} | {r['status']} | {r.get('parent') or '–'} | {r.get('decision') or '(base)'} |")
    L += ["", "## Limitations", "",
          "* Synthetic data: the users come from the project's simulator; its habits are drawn around CERT r6.2 summary "
          "statistics (behavior_agent/simulate/reference.py). This dependency is isolated in behavior_agent/continual_demo; behavior_agent/continual "
          "never reads it. Real Data Agent data are needed before trusting any number here.",
          "* Small data: about 20 tokens per user-day; a 99.9 % threshold calibrated on a few thousand tokens is close to their "
          "maximum, so false-positive rates and recalls are counts of a handful of tokens and the 2 % relative gates are very strict.",
          "* The base model was trained on CERT; on simulated Data Agent data it is out of its domain, so a large first-cycle "
          "improvement of the reconstruction loss mostly measures this domain gap.",
          "* Recall is token-level at the version's own 99.9 % threshold; it says nothing about the ranking or the reports of "
          "the daily pipeline, which still use the frozen model only.",
          "* Data volume: about 42 new + 14 anchor windows of 128 tokens per cycle; cycle 2's training was still improving at the "
          "last epoch (max_epochs). Gate results on a few dozen windows are fragile: cycle 1 was rejected because ONE more "
          "false-positive token (stability FPR +9 %) and ONE fewer detected S2 token (recall 4 -> 3 tokens) crossed the 2 % limits.",
          "* Because cycle 1 was rolled back, cycle 2 started again from the base model (parent 1.0.0) and the reservoir stayed "
          "empty: continuing from a previous adapter with the L2 penalty and reservoir sampling are covered by the tests "
          "(tests/test_continual_*.py), not by this demonstration.",
          "* r=16 gives 98,304 trainable parameters, 15 % of this small base model (644,182). r=4 (24,576) and r=8 (49,152) are "
          "supported (`lora_r` / `lora_alpha` in data/continual/config.json) for comparison runs; they were not compared here.",
          "* The slow attacker's days without any alert are 'clean' for the curation and can be learnt; the attack suite (other "
          "users, same scenario family) is the safeguard, and analyst labels (true_positive) remove known attack days."]
    out = ROOT / "reports" / "continual" / "DEMO.md"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out
