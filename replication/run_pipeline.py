#!/usr/bin/env python3
"""Run the FROZEN v27 pipeline on the replication universe, writing to a replication-only output dir
so the original frozen panel is never touched.  All hyper-parameters are left at their defaults =
the US-panel frozen values (train 504, rebal 42, target 252, sub-win 252, cal-step 63, ridge, kNN k=8,
2-day embargo).  Plotting is disabled (headless / speed)."""
import os, sys
_AD = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_AD, ".."))
sys.path.insert(0, os.path.join(_ROOT, "pipeline"))
import build_panel as m

m.OUT = os.path.join(_AD, "v27_out")          # replication-only output dir
os.makedirs(m.OUT, exist_ok=True)
m.gen_plots = lambda *a, **k: None            # no plots (headless, faster)

sys.argv = ["run_pipeline",
            "--returns-csv", os.path.join(_AD, "returns_log.csv"),
            "--sector-map-csv", os.path.join(_AD, "sector_map.csv")]
m.main()
print("OUT_DIR:", m.OUT)
