"""Default locations of datasets, checkpoints and results. Every path can be overridden by an environment variable."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("PHYSIQA_DATA_ROOT", os.path.join(REPO_ROOT, "datasets"))
CKPT_DIR = os.environ.get("PHYSIQA_CKPT_DIR", os.path.join(REPO_ROOT, "checkpoints"))
RESULTS_DIR = os.environ.get("PHYSIQA_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
FIG_DIR = os.environ.get("PHYSIQA_FIG_DIR", os.path.join(RESULTS_DIR, "figures"))
