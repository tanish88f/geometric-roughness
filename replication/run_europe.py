"""Build the European panel with the settings of the main sample. Run fetch_europe.py first."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
import build_panel  # noqa: E402

folder = HERE / "europe"
sys.argv = ["build_panel", "--returns-csv", str(folder / "returns_log.csv"), "--sector-map-csv", str(folder / "sector_map.csv"),
            "--out", str(HERE.parent / "data/panel_europe.csv")]
build_panel.main()
