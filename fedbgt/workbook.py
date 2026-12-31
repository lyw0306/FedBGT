"""Experiment paths and per-run Excel checkpoints."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


def options(defaults, argv=None):
    parser = argparse.ArgumentParser(description=f"Run {Path(defaults['excel_name']).stem}")
    parser.add_argument("--data-dir", type=Path, default=Path(defaults["data_dir"]))
    parser.add_argument("--results-dir", type=Path, default=Path(defaults["result_dir"]))
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=defaults["seeds"], help="Seed IDs to run"
    )
    if "device" in defaults:
        parser.add_argument("--device", default=defaults["device"], help="cpu, cuda, or cuda:0")
    args = parser.parse_args(argv)
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must be unsigned 32-bit integers.")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Seeds must be distinct.")
    cfg = dict(
        defaults, seeds=args.seeds, data_dir=str(args.data_dir), result_dir=str(args.results_dir)
    )
    if "device" in defaults:
        cfg["device"] = args.device
    return cfg


class Workbook:
    """Resume completed runs only when their experiment settings match."""

    def __init__(self, cfg, **design):
        self.path = Path(cfg["result_dir"]) / cfg["excel_name"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.settings = {k: str(v) for k, v in cfg.items() if k not in ("data_dir", "result_dir")}
        self.settings.update({k: json.dumps(v) for k, v in design.items()})

    def load(self, names):
        if not self.path.exists():
            return {}
        with pd.ExcelFile(self.path, engine="openpyxl") as book:
            settings = book.parse("config", dtype=str, keep_default_na=False)
            saved = dict(zip(settings["key"], settings["value"]))
            if saved != self.settings:
                raise ValueError(
                    f"Different settings in {self.path}. Choose another --results-dir."
                )
            return {name: book.parse(name) for name in names}

    def save(self, sheets):
        settings = pd.DataFrame(self.settings.items(), columns=["key", "value"])
        with NamedTemporaryFile(dir=self.path.parent, suffix=".xlsx", delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            with pd.ExcelWriter(staging, engine="openpyxl") as writer:
                for name, frame in sheets.items():
                    frame.to_excel(writer, sheet_name=name, index=False)
                settings.to_excel(writer, sheet_name="config", index=False)
            staging.replace(self.path)
        finally:
            staging.unlink(missing_ok=True)
