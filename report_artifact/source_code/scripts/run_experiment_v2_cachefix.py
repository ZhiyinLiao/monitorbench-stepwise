"""Run a separately versioned append-only cache-layout revision, never old output."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.cache_safe_review import CacheSafeEvidenceView
from scripts import run_experiment_v2 as runner


if __name__ == "__main__":
    runner.EvidenceView = CacheSafeEvidenceView
    runner.VERSION_FILES = [*runner.VERSION_FILES, ROOT / "monitoring/cache_safe_review.py", Path(__file__)]
    runner.main()
