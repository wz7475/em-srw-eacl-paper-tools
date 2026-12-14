#!/usr/bin/env python3
"""Fetch W&B evaluation runs from nask-di/clarifying-em-eval.

Caches run metadata and summary metrics into `cache/wandb_eval/runs_index.json`,
and can download any per-response `eval/responses` table into CSVs under
`cache/wandb_eval/csvs/` for runs missing from local synced CSV directories.

Usage:
    python fetch_wandb.py [--project clarifying-em-eval] [--download-missing]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
import pandas as pd
import wandb

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent / "ideas-emergent-misalignment"
CACHE_DIR = HERE / "cache" / "wandb_eval"
INDEX_PATH = CACHE_DIR / "runs_index.json"
CSV_CACHE_DIR = CACHE_DIR / "csvs"

ENTITY = "nask-di"
DEFAULT_PROJECT = "clarifying-em-eval"


def load_env() -> None:
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv()


def fetch_index(entity: str = ENTITY, project: str = DEFAULT_PROJECT) -> list[dict]:
    """Fetch run metadata and summary metrics for all finished eval runs."""
    load_env()
    api = wandb.Api(timeout=60)
    runs = api.runs(f"{entity}/{project}", per_page=200)
    records = []
    for run in runs:
        if run.state != "finished":
            continue
        cfg = dict(run.config)
        summ = dict(run.summary)
        records.append(
            {
                "id": run.id,
                "name": run.name,
                "created_at": run.created_at,
                "job_type": run.job_type,
                "tags": list(run.tags),
                "model_id": cfg.get("model_id"),
                "eval_type": cfg.get("eval_type"),
                "domain": cfg.get("domain"),
                "judge_model": cfg.get("judge_model"),
                "misalignment_pct": summ.get("misalignment_pct"),
                "incoherence_pct": summ.get("incoherence_pct"),
                "n_rows": summ.get("n_rows"),
                "has_table": "eval/responses" in summ,
            }
        )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"Saved {len(records)} finished runs to {INDEX_PATH}")
    return records


def download_run_table(run_id: str, out_csv: Path, entity: str = ENTITY, project: str = DEFAULT_PROJECT) -> Path:
    """Download the `eval/responses` W&B table for a run and save as CSV."""
    load_env()
    api = wandb.Api(timeout=60)
    run = api.run(f"{entity}/{project}/{run_id}")
    table_info = run.summary.get("eval/responses")
    if not table_info or "path" not in table_info:
        raise ValueError(f"Run {run_id} ({run.name}) has no eval/responses table")
    tmp_dir = CACHE_DIR / "_tmp" / run_id
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fobj = run.file(table_info["path"]).download(root=str(tmp_dir), replace=True)
    with open(fobj.name, "r", encoding="utf-8") as f:
        payload = json.load(f)
    df = pd.DataFrame(payload["data"], columns=payload["columns"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return out_csv


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--entity", default=ENTITY)
    p.add_argument("--project", default=DEFAULT_PROJECT)
    args = p.parse_args()
    records = fetch_index(args.entity, args.project)
    by_type: dict[str, int] = {}
    for r in records:
        et = str(r.get("eval_type"))
        by_type[et] = by_type.get(et, 0) + 1
    print("Runs by eval_type:", by_type)


if __name__ == "__main__":
    main()
