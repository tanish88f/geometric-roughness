"""Synthetic control: does the operator-implied roughness follow the realized roughness?

Two kinds of synthetic sector are pushed through the estimation pipeline: fields that propagate on a
ring, and a factor model with no graph. Theory predicts a positive rank correlation between
1/2 - d_hat/4 and the realized roughness on the first kind. Run: python analysis/negative_control.py
(about two minutes). Writes results/negative_control.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import grt_spde_validation as g


def main():
    out = {}
    for label, quick in (("quick_20_sectors", True), ("full_40_sectors", False)):
        cfg = g.CFG()
        cfg.quick = quick
        _, summary = g.experiment_F(cfg)
        out[label] = {r["kind"]: {k: v for k, v in r.items() if k != "kind"}
                      for r in json.loads(summary.to_json(orient="records", double_precision=6))}
    path = ROOT / "results" / "negative_control.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
