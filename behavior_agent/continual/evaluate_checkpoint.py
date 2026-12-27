"""Evaluation gate: candidate adapter_v{N} vs the active version (v{N-1}, or the base model in the first cycle).

    python -m behavior_agent.continual.evaluate_checkpoint --candidate 1.1.0 [--reference 1.0.0] [--out report.json]
    exit code 0 = PROMOTE, 1 = ROLLBACK

Fixed suites (data/continual/suites/, built once with behavior_agent.continual.suites, never trained on):
  stability   normal company workflows and historical Data Agent behaviour. FAIL if a primary metric (reconstruction loss
              on normal tokens, false-positive rate at the version's own thresholds) is worse by more than 2 % relative.
  plasticity  held-out recent legitimate behaviour shifts. PASS only if the reconstruction loss improves by >= 1 % relative
              AND the bootstrap 95 % CI of the improvement excludes 0.
  attack      fixed simulated attack scenarios (can be disabled). FAIL if recall (overall or of any scenario) drops by more
              than 2 % relative: an adapter that learns "everything is normal" would pass the two other suites.
Every version is scored with ITS OWN calibration (scores of different adapters are not on the same scale).
Bootstrap: paired, over windows (both versions see the same resampled windows), percentile CI. Relative changes of rates are
computed against max(rate, rate_floor) so that 0 -> 0.0001 is not an infinite change."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from behavior_agent.continual import calibration as C
from behavior_agent.continual import tokens as T
from behavior_agent.continual.config import CONTINUAL_DIR, ContinualConfig

SUITES_DIR = CONTINUAL_DIR / "suites"
SUITES = ("stability", "plasticity", "attack")


# ------------------------------------------------------------------ per-token outputs of one version on one suite
def suite_outputs(scorer, ws: T.WindowSet, cfg: ContinualConfig) -> dict:
    se, et = T.window_errors(scorer.model, ws)
    o = ws.own & ws.real
    wi, li = np.nonzero(o)
    mod = ws.mod[wi, li].astype(np.int64)
    timed = (ws.tf[wi, li, 4] > 0).astype(np.float32)
    e_dim, e_time = se[wi, li], et[wi, li]
    s = C.score(scorer.cal, mod, timed, e_dim, e_time, cfg.top_dims)
    dims = np.array(T.model_config()["model_args"]["mod_dims"])
    loss = e_dim.sum(1) / dims[mod] + e_time * timed                    # token_errors' e_feat + e_time (clean input)
    lab = ws.label[wi, li] if ws.label is not None else np.zeros(len(wi), np.int8)
    sc = ws.scen[wi, li] if ws.scen is not None else np.full(len(wi), -1)
    return {"window": wi, "mod": mod, "loss": loss.astype(np.float64), "alert": s["alert"].to_numpy().astype(np.int64),
            "surprise": s["surprise"].to_numpy().astype(np.float64), "risk": s["event_risk"].to_numpy().astype(np.float64),
            "label": lab.astype(np.int64), "scen": sc.astype(np.int64), "scen_names": ws.scen_names, "n_windows": len(ws)}


# ------------------------------------------------------------------ metrics
def _auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    allv = np.r_[pos, neg]; r = allv.argsort().argsort().astype(float) + 1
    # midranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r); r = (sums / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _ap(y, s):
    if not (y == 1).any():
        return None
    o = np.argsort(-s, kind="stable"); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def _per_window(out: dict, mask: np.ndarray, value: np.ndarray) -> np.ndarray:
    return np.bincount(out["window"][mask], value[mask], minlength=out["n_windows"])


def window_sums(out: dict) -> dict:
    """Numerators / denominators per window, for the bootstrap."""
    norm = out["label"] == 0; mal = out["label"] == 1
    d = {"loss_sum": _per_window(out, norm, out["loss"]), "loss_n": _per_window(out, norm, np.ones(len(norm))),
         "fp": _per_window(out, norm, out["alert"].astype(float)), "norm_n": _per_window(out, norm, np.ones(len(norm))),
         "tp": _per_window(out, mal, out["alert"].astype(float)), "mal_n": _per_window(out, mal, np.ones(len(mal)))}
    for j, name in enumerate(out["scen_names"]):
        m = mal & (out["scen"] == j)
        if m.any():
            d[f"tp|{name}"] = _per_window(out, m, out["alert"].astype(float)); d[f"mal_n|{name}"] = _per_window(out, m, np.ones(len(m)))
    return d


def metrics_from_sums(d: dict, w: np.ndarray | None = None) -> dict:
    """Metrics from per-window sums, optionally weighted by bootstrap counts w (B, W) -> arrays of length B."""
    agg = (lambda a: a.sum()) if w is None else (lambda a: w @ a)
    div = lambda a, b: np.divide(agg(a), agg(b), out=np.full(np.shape(agg(b)), np.nan), where=agg(b) > 0)
    m = {"recon_loss": div(d["loss_sum"], d["loss_n"]), "fpr": div(d["fp"], d["norm_n"])}
    if d["mal_n"].sum() > 0:
        m["recall"] = div(d["tp"], d["mal_n"])
        for k in d:
            if k.startswith("tp|"):
                name = k.split("|", 1)[1]
                m[f"recall|{name}"] = div(d[k], d[f"mal_n|{name}"])
    return m


def module_aucs(out: dict) -> dict:
    mods = T.model_config()["modules"]; res = {}
    keep = out["label"] != 2                                         # attack_context is neither positive nor negative
    for k, m in enumerate(mods):
        w = keep & (out["mod"] == k)
        y = (out["label"][w] == 1).astype(int); s = out["surprise"][w]
        res[m] = {"roc_auc": _auc(y, s), "pr_auc": _ap(y, s), "malicious_tokens": int(y.sum()), "tokens": int(w.sum())}
    return res


def rel_change(new, old, floor):
    return (new - old) / np.maximum(np.abs(old), floor)


def compare(ref_out: dict, cand_out: dict, cfg: ContinualConfig, rng: np.random.Generator) -> dict:
    """Point metrics of both versions, deltas, relative deltas and paired bootstrap CIs."""
    dr, dc = window_sums(ref_out), window_sums(cand_out)
    W = ref_out["n_windows"]
    mr, mc = metrics_from_sums(dr), metrics_from_sums(dc)
    idx = rng.integers(0, W, (cfg.bootstrap, W)) if W else np.zeros((cfg.bootstrap, 0), int)
    wts = np.zeros((cfg.bootstrap, W)); np.add.at(wts, (np.repeat(np.arange(cfg.bootstrap), W), idx.ravel()), 1)
    br, bc = metrics_from_sums(dr, wts), metrics_from_sums(dc, wts)
    lo_q, hi_q = (1 - cfg.ci) / 2, 1 - (1 - cfg.ci) / 2
    res = {}
    for k in mr:
        floor = 1e-12 if k == "recon_loss" else cfg.rate_floor
        delta = bc[k] - br[k]; rel = rel_change(bc[k], br[k], floor)
        ok = np.isfinite(delta)
        res[k] = {"reference": float(mr[k]), "candidate": float(mc[k]), "delta": float(mc[k] - mr[k]),
                  "rel_delta": float(rel_change(mc[k], mr[k], floor)),
                  "delta_ci": [float(np.quantile(delta[ok], lo_q)), float(np.quantile(delta[ok], hi_q))] if ok.any() else None,
                  "rel_delta_ci": [float(np.quantile(rel[ok], lo_q)), float(np.quantile(rel[ok], hi_q))] if ok.any() else None}
    # per-module ROC-AUC / PR-AUC with bootstrap CI of the delta (attack suite)
    if (ref_out["label"] == 1).any():
        ar, ac = module_aucs(ref_out), module_aucs(cand_out)
        nb = min(cfg.bootstrap, 200)
        per_w = [np.flatnonzero(ref_out["window"] == i) for i in range(W)]
        for m in ar:
            if ar[m]["roc_auc"] is None:
                continue
            draws = {"roc_auc": [], "pr_auc": []}
            for b in range(nb):
                sel = np.concatenate([per_w[i] for i in idx[b]]) if W else np.zeros(0, int)
                mk = (ref_out["mod"][sel] == T.model_config()["modules"].index(m)) & (ref_out["label"][sel] != 2)
                y = (ref_out["label"][sel][mk] == 1).astype(int)
                for key, f in (("roc_auc", _auc), ("pr_auc", _ap)):
                    a, c = f(y, ref_out["surprise"][sel][mk]), f(y, cand_out["surprise"][sel][mk])
                    if a is not None and c is not None:
                        draws[key].append(c - a)
            for key in ("roc_auc", "pr_auc"):
                d = np.array(draws[key])
                res[f"{key}|{m}"] = {"reference": ar[m][key], "candidate": ac[m][key],
                                     "delta": None if ar[m][key] is None else ac[m][key] - ar[m][key],
                                     "delta_ci": [float(np.quantile(d, lo_q)), float(np.quantile(d, hi_q))] if len(d) else None,
                                     "malicious_tokens": ar[m]["malicious_tokens"]}
    res["_sizes"] = {"windows": int(W), "normal_tokens": int(dr["norm_n"].sum()), "malicious_tokens": int(dr["mal_n"].sum())}
    return res


# ------------------------------------------------------------------ the gate (pure function, tested on fixtures)
def gate(suite_metrics: dict, cfg: ContinualConfig) -> dict:
    """suite_metrics: {suite: compare() output}. Returns per-suite pass/fail with reasons and the decision."""
    out = {}
    s = suite_metrics.get("stability")
    if s is None:
        out["stability"] = {"pass": False, "reasons": ["stability suite missing"]}
    else:
        reasons = [f"{k}: {s[k]['reference']:.6g} -> {s[k]['candidate']:.6g} ({s[k]['rel_delta']:+.2%}, limit +{cfg.stability_max_rel_degradation:.0%})"
                   for k in ("recon_loss", "fpr") if k in s and s[k]["rel_delta"] > cfg.stability_max_rel_degradation]
        out["stability"] = {"pass": not reasons, "reasons": reasons or ["no primary metric degraded by more than "
                                                                         f"{cfg.stability_max_rel_degradation:.0%}"]}
    p = suite_metrics.get("plasticity")
    if p is None:
        out["plasticity"] = {"pass": False, "reasons": ["plasticity suite missing"]}
    else:
        r = p["recon_loss"]; gain = -r["rel_delta"]; ci = r["delta_ci"]
        reasons = []
        if gain < cfg.plasticity_min_rel_gain:
            reasons.append(f"recon_loss improvement {gain:+.2%} < required {cfg.plasticity_min_rel_gain:.0%}")
        if ci is None or ci[1] >= 0:
            reasons.append(f"95% CI of the loss change {ci} does not exclude 0")
        out["plasticity"] = {"pass": not reasons, "reasons": reasons or [f"recon_loss improved {gain:+.2%}, CI {ci} excludes 0"]}
    if cfg.attack_suite_enabled:
        a = suite_metrics.get("attack")
        if a is None:
            out["attack"] = {"pass": False, "reasons": ["attack suite missing (disable it in the config to skip)"]}
        else:
            reasons = []
            for k, v in a.items():
                if not (k == "recall" or k.startswith("recall|")):
                    continue
                drop = -v["rel_delta"]
                if v["reference"] > 0 and drop > cfg.attack_max_rel_drop:
                    reasons.append(f"{k}: {v['reference']:.4f} -> {v['candidate']:.4f} (drop {drop:.2%}, limit {cfg.attack_max_rel_drop:.0%})")
            if "recall" not in a:
                reasons.append("attack suite has no malicious tokens")
            out["attack"] = {"pass": not reasons, "reasons": reasons or [f"no recall drop above {cfg.attack_max_rel_drop:.0%}"]}
    else:
        out["attack"] = {"pass": True, "skipped": True, "reasons": ["attack suite disabled in the config"]}
    decision = "PROMOTE" if all(v["pass"] for v in out.values()) else "ROLLBACK"
    return {"suites": out, "decision": decision}


# ------------------------------------------------------------------ full evaluation
def load_suites(folder: str | Path = SUITES_DIR) -> dict:
    folder = Path(folder)
    return {n: T.WindowSet.load(folder / f"{n}.npz") for n in SUITES if (folder / f"{n}.npz").exists()}


def evaluate(candidate, reference, cfg: ContinualConfig, suites: dict | None = None, meta: dict | None = None) -> dict:
    """candidate / reference: VersionScorer (each with its own calibration)."""
    suites = load_suites() if suites is None else suites
    rng = np.random.default_rng(cfg.seed)
    metrics, extra = {}, {}
    for name, ws in suites.items():
        if name == "attack" and not cfg.attack_suite_enabled:
            continue
        ro, co = suite_outputs(reference, ws, cfg), suite_outputs(candidate, ws, cfg)
        metrics[name] = compare(ro, co, cfg, rng)
        extra[name] = {"digest": ws.digest(), "windows": len(ws)}
    g = gate(metrics, cfg)
    return {"schema": "behavior_agent.continual.gate/1", **(meta or {}), "candidate": candidate.version, "reference": reference.version,
            "calibration": {"candidate": {"thresholds": candidate.cal.thresholds, "n_tokens": candidate.cal.n_tokens},
                            "reference": {"thresholds": reference.cal.thresholds, "n_tokens": reference.cal.n_tokens}},
            "suites_used": extra, "metrics": metrics, "gate": g["suites"], "decision": g["decision"],
            "settings": {k: getattr(cfg, k) for k in ("stability_max_rel_degradation", "plasticity_min_rel_gain", "attack_suite_enabled",
                                                       "attack_max_rel_drop", "rate_floor", "bootstrap", "ci", "seed")}}


def recalibrated(scorers: list, table, rows, cfg: ContinualConfig, meta: dict) -> list:
    """The same versions, each recalibrated on the same clean calibration tokens (comparable thresholds)."""
    from behavior_agent.continual import scorer as S
    out = []
    for sc in scorers:
        e = T.table_errors(sc.model, table, rows)
        cal = C.fit(e["e_dim"], e["e_time"], e["mod"], e["timed"], cfg.alert_quantile, cfg.top_dims, {**meta, "version": sc.version})
        out.append(S.VersionScorer(sc.model, cal, sc.version, cfg.top_dims))
    return out


def main():
    from behavior_agent.continual import config as cf, registry as R
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", required=True, help="version id in the registry")
    ap.add_argument("--reference", help="version id (default: the active version)")
    ap.add_argument("--data-dir", help="Data Agent export holding the candidate's calibration days (default: the one it was trained on)")
    ap.add_argument("--suites-dir", default=str(SUITES_DIR)); ap.add_argument("--out"); ap.add_argument("--config")
    a = ap.parse_args()
    cfg = cf.load(a.config); reg = R.Registry()
    ref_v = a.reference or reg.active()
    rec = reg.get(a.candidate)
    cand, ref = R.version_scorer(reg, a.candidate, cfg), R.version_scorer(reg, ref_v, cfg)
    days_p = Path(rec["calibration_dir"]) / "days.json"
    data_dir = a.data_dir or rec.get("data_dir")
    note = "both versions recalibrated on the candidate's clean calibration days"
    if days_p.exists() and data_dir:
        days = {tuple(x) for x in json.loads(days_p.read_text(encoding="utf-8"))}
        tab = T.token_table(T.load_events(data_dir, cfg.path_adapter))
        rows = np.flatnonzero([k in days for k in zip(tab.tokens["user"], tab.tokens["day"])])
        cand, ref = recalibrated([cand, ref], tab, rows, cfg, {"calibration_window": rec.get("calibration_window"), "tokens": int(len(rows))})
    else:
        note = "WARNING: stored calibrations of different windows are compared (thresholds not comparable)"
    rep = evaluate(cand, ref, cfg, load_suites(a.suites_dir), {"data_window": rec.get("data_window"), "calibration_note": note})
    txt = json.dumps(rep, indent=2, default=str)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(json.dumps({"decision": rep["decision"], "calibration_note": note, "gate": rep["gate"]}, indent=2))
    sys.exit(0 if rep["decision"] == "PROMOTE" else 1)


if __name__ == "__main__":
    main()
