"""Auto-export service: continuously exports database to CERT CSV files at regular intervals.
Run this alongside the server and agents to keep CSV files up-to-date for ML model ingestion."""
import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("auto_export")


def get_local_timezone() -> str:
    """Auto-detect system timezone."""
    try:
        import tzlocal
        return str(tzlocal.get_localzone())
    except:
        # Fallback: use UTC offset
        import time
        offset_seconds = -time.timezone if time.daylight == 0 else -time.altzone
        offset_hours = offset_seconds // 3600
        return f"Etc/GMT{-offset_hours:+d}"


def export_to_csv(db_path: str, output_dir: str, timezone: str | None = None, synthetic_dir: str | None = None,
                  mode: str = "unified", labels_out: str | None = None) -> dict:
    """Export database to CERT-format CSV files. Returns count by modality.
    mode 'unified' (default): Data Agent collectors and the LLM generator -> ONE dataset in output_dir (one model input);
      generated events carry their own employee identity; their labels -> labels_out (outside output_dir, evaluation only).
    mode 'separate' (previous behaviour): real -> output_dir, synthetic -> synthetic_dir (+ labels.csv)."""
    if timezone is None:
        timezone = get_local_timezone()
    from data_agent.export.to_cert_csv import export
    if mode == "unified":
        return {"unified": export(db_path, output_dir, timezone, dataset="unified", labels_out=labels_out)}
    counts = {"real": export(db_path, output_dir, timezone, dataset="real")}
    if synthetic_dir:
        counts["synthetic"] = export(db_path, synthetic_dir, timezone, dataset="synthetic")
    return counts


def main():
    parser = argparse.ArgumentParser(description="Auto-export service for continuous CSV generation")
    parser.add_argument("--db", default="data/raw_events.db", help="Path to raw events database")
    parser.add_argument("--out", default="data/cert", help="Output directory for CSV files")
    parser.add_argument("--mode", choices=["unified", "separate"], default="unified",
                        help="unified: one shared dataset (default); separate: real and synthetic in two folders")
    parser.add_argument("--labels-out", default="data/labels/labels.csv", help="unified: synthetic labels (evaluation only)")
    parser.add_argument("--synthetic-out", default="data/synthetic", help="separate mode: synthetic CSV files + labels.csv")
    parser.add_argument("--tz", default=None, help="Timezone for timestamps (default: auto-detect from system)")
    parser.add_argument("--interval", type=int, default=60, help="Export interval in seconds (default: 60)")
    args = parser.parse_args()
    
    db_path = Path(args.db)
    output_dir = Path(args.out)
    
    # Auto-detect timezone if not specified
    timezone = args.tz if args.tz else get_local_timezone()
    
    log.info(f"Auto-export service started")
    log.info(f"  Database: {db_path}")
    log.info(f"  Output: {output_dir} (mode: {args.mode})")
    if args.mode == "unified":
        log.info(f"  Labels: {args.labels_out} (evaluation only, not read by the model)")
    log.info(f"  Interval: {args.interval} seconds")
    log.info(f"  Timezone: {timezone}")
    
    while True:
        try:
            if not db_path.exists():
                log.warning(f"Database not found: {db_path}. Waiting...")
                time.sleep(args.interval)
                continue
            
            counts = export_to_csv(str(db_path), str(output_dir), timezone, args.synthetic_out, args.mode, args.labels_out)
            log.info(f"Exported: {counts}")
            
        except Exception as e:
            log.error(f"Export failed: {e}", exc_info=True)
        
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
