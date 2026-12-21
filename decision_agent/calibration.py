"""Probability of a real threat for a case: a mapping FITTED on labelled cases, never a hand-written threshold.

Inputs of the mapping (both from the Behavior Agent report, raw statistics rather than 0-100 percentiles, which all
reach ~100 inside a suspicious period and would not separate one period from another):
    ba_stat_peak        the Behavior Agent's combined (Fisher) statistic at its peak in the period
    model_peak_weight   the model's strongest single red event in the period (contribution x reliability)
Mapping: logistic regression on the two standardised inputs, with a weak standard-normal prior on the coefficients
(ridge, lambda = 1: statistical regularisation so a handful of cases cannot give probabilities of exactly 0 or 1).

Labelled cases (table `labelled` in decision.db), one per suspicious period:
    analyst     an analyst's verdict on a case (feedback.py, step 8): ALWAYS wins over a simulation label
    simulation  bootstrap from the simulator's labels (period overlaps an attack episode of that employee), written by
                `python -m decision_agent.calibration --bootstrap-simulation`; like cyberia/risk/evaluate.py, the only
                place that reads the labels; the agent itself never does
The probability of a case is computed WITHOUT that case's own label (leave-one-out), so a case never grades itself.
The mapping is used only once the labelled set holds at least one threat and one benign case; otherwise the
probability is None ("unknown"), and the hypothesis becomes insufficient_data."""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

FEATURES = ("ba_stat_peak", "model_peak_weight")
RIDGE = 1.0


def features(report: dict) -> list[float]:
    return [float(report.get(f) or 0.0) for f in FEATURES]


def fit(X: np.ndarray, y: np.ndarray) -> dict | None:
    """Ridge logistic regression by Newton steps (IRLS). None if the labels do not have both outcomes."""
    if len(y) == 0 or y.min() == y.max():
        return None
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    pen = np.r_[0.0, np.full(Z.shape[1] - 1, RIDGE)]          # the intercept is not penalised
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + pen * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pen) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "n": int(len(y)), "n_threat": int(y.sum()),
            "n_benign": int(len(y) - y.sum())}


def predict(model: dict, x: list[float]) -> float:
    z = (np.asarray(x, dtype=float) - np.asarray(model["mu"])) / np.asarray(model["sd"])
    s = model["w"][0] + float(np.dot(model["w"][1:], z))
    return 1.0 / (1.0 + math.exp(-s))


def probability(rows: list[dict], report: dict) -> dict:
    """rows: labelled cases [{"period_id", "label" (1 threat / 0 benign), "x": [..], "source"}]."""
    use = {}
    for r in rows:                                            # one label per period, an analyst's wins
        k = r["period_id"]
        if k not in use or (r["source"] == "analyst" and use[k]["source"] != "analyst"):
            use[k] = r
    train = [r for k, r in use.items() if k != report.get("period_id")]      # leave-one-out
    X = np.array([r["x"] for r in train], dtype=float).reshape(-1, len(FEATURES))
    y = np.array([r["label"] for r in train], dtype=float)
    m = fit(X, y)
    if m is None:
        return {"p": None, "status": "unknown: the labelled cases do not include both a real threat and a benign case yet",
                "n": int(len(y)), "sources": sorted({r["source"] for r in train})}
    return {"p": round(predict(m, features(report)), 4), "status": "calibrated", "n": m["n"], "n_threat": m["n_threat"],
            "n_benign": m["n_benign"], "sources": sorted({r["source"] for r in train}), "leave_one_out": True,
            "inputs": dict(zip(FEATURES, features(report)))}


# ------------------------------------------------------------------------------------------------ bootstrap (labels)
def bootstrap_from_simulation(dataset: str = "unified") -> dict:
    """Label every Behavior Agent period of a SIMULATED employee: threat if it overlaps one of their attack episodes."""
    from cyberia.behavior_agent.score_compare import episodes
    from cyberia.risk import store as rstore
    from decision_agent import store
    eps, sim_users = episodes(dataset)
    con = rstore.connect(rstore.path(dataset), readonly=True)
    try:
        pers = [json.loads(r["body"]) for r in con.execute("SELECT body FROM ba_periods")]
    finally:
        con.close()
    rows = []
    for p in pers:
        if p["user"] not in sim_users:
            continue
        hit = [e["scenario"] for e in eps if e["user"] == p["user"] and e["start"] <= p["end"] and e["end"] >= p["start"]]
        rows.append({"period_id": p["period_id"], "user": p["user"], "label": int(bool(hit)), "x": features(p),
                     "source": "simulation", "note": ", ".join(hit) or "no attack episode in the period"})
    dc = store.connect(store.path(dataset))
    try:
        dc.execute("DELETE FROM labelled WHERE source='simulation'")
        for r in rows:
            dc.execute("INSERT INTO labelled(period_id, user, label, x, source, note, wall) VALUES(?,?,?,?,?,?,datetime('now'))",
                       (r["period_id"], r["user"], r["label"], json.dumps(r["x"]), r["source"], r["note"]))
        store.audit(dc, None, None, "calibration", {"bootstrap": "simulation labels", "cases": len(rows),
                                                   "threat": sum(r["label"] for r in rows)})
        dc.commit()
    finally:
        dc.close()
    return {"labelled": len(rows), "threat": sum(r["label"] for r in rows), "benign": sum(1 - r["label"] for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified")
    ap.add_argument("--bootstrap-simulation", action="store_true", help="label the simulated employees' periods from the simulator's labels")
    a = ap.parse_args()
    if a.bootstrap_simulation:
        print(json.dumps(bootstrap_from_simulation(a.dataset), indent=1))


if __name__ == "__main__":
    main()
