"""Where the scripts of this folder read and write. Everything is relative to the repository.

Set V3_RESULTS, V3_PAPER or V3_REPO to work on a copy.
"""
import os
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(SCRIPTS)
RESULTS = os.environ.get("V3_RESULTS", os.path.join(V3, "results"))
PAPER = os.environ.get("V3_PAPER", os.path.join(V3, "paper"))
TABLES = os.path.join(PAPER, "tables")
REPO = os.environ.get("V3_REPO", os.path.dirname(V3))
DATA = os.path.join(REPO, "data", "processed", "aa_analysis_models.csv")
CANON = os.path.join(REPO, "data", "processed", "lobo_metrics_full.csv")
