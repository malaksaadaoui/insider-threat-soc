"""One monthly cycle: curation -> replay -> training -> calibration -> gate -> registry / deployment.

    python -m behavior_agent.continual.run_cycle --cycle-date 2026-03-01 [--data-dir data/pipeline/unified] [--manual-approval] [--dry-run]

  * the cycle runs on cycle_day_of_month and at least min_days_between_cycles after the previous cycle; any other date is an
    off-cycle training and needs --manual-approval (recorded in the run summary)
  * --dry-run: everything is computed and written to the run folder, but the registry, the anchors and the served model
    are not touched
  * the original model stays the default: nothing here changes the daily pipeline (pipeline.ACTIVE_ADAPTER stays None)
Run folder: data/continual/runs/<cycle_date>_<time>/ (config.json, log.txt, curation.json, manifest.json, summary.json)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent.continual import calibration as C
from behavior_agent.continual import data_curation, deploy, evaluate_checkpoint as E, registry as R, replay, scorer as S, train_cycle
from behavior_agent.continual import tokens as T
from behavior_agent.continual.config import CONTINUAL_DIR, ContinualConfig


def cadence_ok(cycle_date: str, cfg: ContinualConfig, reg: R.Registry) -> tuple[bool, str]:
    d = pd.Timestamp(cycle_date)
    if d.day != cfg.cycle_day_of_month:
        return False, f"{cycle_date} is not the monthly cycle day ({cfg.cycle_day_of_month})"
    last = [reg.get(v).get("cycle_date") for v in reg.versions() if reg.get(v).get("cycle_date")]
    if last:
        gap = (d - pd.Timestamp(max(last))).days
        if gap < cfg.min_days_between_cycles:
            return False, f"only {gap} days since the previous cycle ({max(last)}), minimum {cfg.min_days_between_cycles}"
    return True, "scheduled monthly cycle"


def run(cycle_date: str, data_dir: str, cfg: ContinualConfig, manual_approval: bool = False, dry_run: bool = False,
        reg: R.Registry | None = None) -> dict:
    reg = reg or R.Registry()
    run_dir = CONTINUAL_DIR / "runs" / f"{cycle_date}_{datetime.now():%H%M%S}"; run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    logf = open(run_dir / "log.txt", "w", encoding="utf-8")

    def log(msg):
        line = f"{datetime.now():%H:%M:%S} {msg}"; print(line); logf.write(line + "\n"); logf.flush()

    summary = {"cycle_date": cycle_date, "data_dir": str(data_dir), "dry_run": dry_run, "run_dir": str(run_dir)}
    try:
        act = reg.active()
        if act is None:
            raise RuntimeError("no active version: run `python -m behavior_agent.continual.registry init --data-dir ...` first")
        ok, why = cadence_ok(cycle_date, cfg, reg)
        summary["cadence"] = why
        if not ok and not manual_approval:
            raise RuntimeError(f"off-cycle training refused: {why} (use --manual-approval)")
        summary["manual_approval"] = bool(manual_approval and not ok)
        log(f"cycle {cycle_date} ({why}{'; manual approval' if summary['manual_approval'] else ''}), active version {act}")

        # 1. data
        tab = T.token_table(T.load_events(data_dir, cfg.path_adapter))
        tk = tab.tokens
        start, calib_start, end = data_curation.window_bounds(cycle_date, cfg)
        s_, e_ = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        win = np.flatnonzero((tk["day"] >= s_) & (tk["day"] < e_))
        log(f"window {s_} .. {e_} (exclusive): {len(win)} tokens, {tk.loc[win, 'user'].nunique()} users")
        if not len(win):
            raise RuntimeError("no data in the training window")

        # 2. curation (clean days = no alert of the ACTIVE version)
        active = R.version_scorer(reg, act, cfg)
        sc = active.score_table(tab, win)
        cur = data_curation.curate(tk.iloc[win], sc[["user", "day", "alert"]], cycle_date, cfg, data_curation.load_labels(cfg))
        (run_dir / "curation.json").write_text(json.dumps(cur.report, indent=2), encoding="utf-8")
        log(f"curation: {cur.report['training_days']} training user-days, {cur.report['calibration_days']} calibration user-days, "
            f"effective user cap {cur.report['effective_user_cap']:.0%}")
        key = list(zip(tk["user"], tk["day"]))
        train_rows = np.array([i for i in win if key[i] in cur.train_days], np.int64)
        calib_rows = np.array([i for i in win if key[i] in cur.calib_days], np.int64)
        if not len(train_rows) or not len(calib_rows):
            raise RuntimeError("no clean training or calibration data after curation")

        # 3. replay dataset
        store = replay.AnchorStore()
        n_cycle = 1 + sum(1 for v in reg.versions() if reg.get(v).get("kind") == "adapter")
        new = T.windows(tab, train_rows)
        anchors = replay.anchors_for_cycle(store, cfg, n_cycle)
        ds, manifest = replay.build_dataset(new, anchors, cfg)
        manifest["cycle"] = n_cycle
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        log(f"replay dataset: {manifest['new_windows']} new + {manifest['anchor_windows']} anchor windows "
            f"({manifest['actual_new_ratio']:.0%} new), anchor sources {manifest['anchor_sources']}")

        # 4. training (continue from the active adapter, if any)
        version = reg.next_version("minor")
        vdir = (run_dir / "candidate") if dry_run else R.version_dir(version)
        parent_adapter = reg.get(act).get("adapter_dir")
        log(f"training candidate {version} (LoRA r={cfg.lora_r}, alpha={cfg.lora_alpha}, parent {act})")
        meta = train_cycle.train(ds, cfg, vdir / "adapter", parent_adapter, act, log)
        log(f"trained: {meta['params']['lora_parameters']:,} LoRA / {meta['params']['base_parameters']:,} base parameters, "
            f"validation loss {meta['validation_loss_before']:.5f} -> {meta['best_validation_loss']:.5f}")

        # 5. calibration of BOTH versions on the same clean calibration window
        cand_model = S.load_model(vdir / "adapter")
        ce = T.table_errors(cand_model, tab, calib_rows); re_ = T.table_errors(active.model, tab, calib_rows)
        cmeta = {"calibration_window": list(cur.calib_window), "tokens": int(len(calib_rows))}
        cand_cal = C.fit(ce["e_dim"], ce["e_time"], ce["mod"], ce["timed"], cfg.alert_quantile, cfg.top_dims, {**cmeta, "version": version})
        ref_cal = C.fit(re_["e_dim"], re_["e_time"], re_["mod"], re_["timed"], cfg.alert_quantile, cfg.top_dims, {**cmeta, "version": act})
        cpaths = cand_cal.save(vdir / "calibration"); ref_cal.save(run_dir / "reference_calibration")
        (vdir / "calibration" / "days.json").write_text(json.dumps(sorted(map(list, cur.calib_days))), encoding="utf-8")
        candidate = S.VersionScorer(cand_model, cand_cal, version, cfg.top_dims)
        reference = S.VersionScorer(active.model, ref_cal, act, cfg.top_dims)

        # 6. gate
        rep = E.evaluate(candidate, reference, cfg, meta={"data_window": cur.report["window"], "cycle_date": cycle_date})
        (vdir / "gate_report.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
        log(f"gate: {rep['decision']} " + json.dumps({k: v['pass'] for k, v in rep['gate'].items()}))
        for k, v in rep["gate"].items():
            for r in v["reasons"]:
                log(f"   {k}: {r}")
        summary.update(version=version, decision=rep["decision"], gate=rep["gate"], params=meta["params"],
                       training={k: meta[k] for k in ("validation_loss_before", "best_validation_loss", "best_epoch", "epochs_run", "seconds")},
                       replay={k: manifest[k] for k in ("windows", "new_windows", "anchor_windows", "actual_new_ratio", "anchor_sources")},
                       curation={k: cur.report[k] for k in ("window", "training_window", "calibration_window", "training_days",
                                                            "calibration_days", "effective_user_cap")},
                       gate_report=str(vdir / "gate_report.json"))

        # 7. registry / deployment
        if dry_run:
            log("dry run: registry, anchors and served model unchanged")
        else:
            rec = {"kind": "adapter", "adapter_dir": str(vdir / "adapter"), "calibration_dir": str(vdir / "calibration"),
                   "data_dir": str(data_dir),
                   "parent": act, "cycle_date": cycle_date, "training_date": datetime.now().isoformat(timespec="seconds"),
                   "data_window": cur.report["window"], "calibration_window": list(cur.calib_window),
                   "replay": {"new_ratio": cfg.new_ratio, "manifest": str(run_dir / "manifest.json"), "sources": manifest["anchor_sources"]},
                   "lora": meta["lora"], "l2_prev_lambda": cfg.l2_prev_lambda, "params": meta["params"],
                   "evaluation_report": str(vdir / "gate_report.json"), "decision": rep["decision"],
                   "metrics": {s: {k: v for k, v in m.items() if not k.startswith("_") and "|" not in k} for s, m in rep["metrics"].items()},
                   "hashes": {"model_pt": meta["hashes"]["model_pt"], "adapter": meta["hashes"]["adapter"],
                              "calibration": T.sha256_file(cpaths["npz"])}}
            reg.add(version, rec, status="candidate")
            if rep["decision"] == "PROMOTE":
                store.update_reservoir(new, cfg.reservoir_capacity, cfg.seed)
                if cfg.shadow_days > 0:
                    until = (pd.Timestamp(cycle_date) + pd.Timedelta(days=cfg.shadow_days)).strftime("%Y-%m-%d")
                    reg.update(version, shadow_from=cycle_date, shadow_until=until)
                    reg.set_status(version, "shadow", f"gate PROMOTE; shadow until {until}")
                    log(f"{version} in shadow until {until} (then: python -m behavior_agent.continual.deploy finalize-shadow)")
                else:
                    deploy.LocalScorerBackend(cfg, reg).swap_active(version)
                    log(f"{version} is active")
            else:
                reg.set_status(version, "rolled_back", "gate ROLLBACK")
                log(f"{version} rejected; {act} stays active")
        summary["status"] = "done"
    except Exception as e:
        summary.update(status="failed", error=f"{type(e).__name__}: {e}")
        log(f"FAILED: {summary['error']}")
        raise
    finally:
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        logf.close()
    return summary


def main():
    from behavior_agent.continual import config as cf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cycle-date", required=True); ap.add_argument("--data-dir", default=str(cf.ROOT / "data" / "pipeline" / "unified"))
    ap.add_argument("--manual-approval", action="store_true"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--config")
    a = ap.parse_args()
    try:
        s = run(a.cycle_date, a.data_dir, cf.load(a.config), a.manual_approval, a.dry_run)
    except Exception:
        sys.exit(2)
    sys.exit(0 if s.get("decision") == "PROMOTE" else 1)


if __name__ == "__main__":
    main()
