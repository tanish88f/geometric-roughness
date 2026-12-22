#!/usr/bin/env python3
"""Run the FROZEN v27 pipeline on the European universe (rung b), output isolated to europe/v27_out.
All hyper-parameters at their US-panel frozen defaults (no re-tuning). Plotting disabled."""
import os, sys
_AD = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_AD, ".."))
sys.path.insert(0, os.path.join(_ROOT, "pipeline"))
import build_panel as m

EU = os.path.join(_AD, "europe")
m.OUT = os.path.join(EU, "v27_out"); os.makedirs(m.OUT, exist_ok=True)
m.gen_plots = lambda *a, **k: None
sys.argv = ["run_europe",
            "--returns-csv", os.path.join(EU, "returns_log.csv"),
            "--sector-map-csv", os.path.join(EU, "sector_map.csv")]
m.main()
print("OUT_DIR:", m.OUT)
