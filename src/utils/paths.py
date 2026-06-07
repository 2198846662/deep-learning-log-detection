from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset" / "HDFS_v1"
PREPROCESSED_DIR = DATASET_DIR / "preprocessed"

RAW_LOG_PATH = DATASET_DIR / "HDFS.log"
EVENT_TRACES_PATH = PREPROCESSED_DIR / "Event_traces.csv"
EVENT_OCCURRENCE_PATH = PREPROCESSED_DIR / "Event_occurrence_matrix.csv"
ANOMALY_LABEL_PATH = PREPROCESSED_DIR / "anomaly_label.csv"
LOG_TEMPLATES_PATH = PREPROCESSED_DIR / "HDFS.log_templates.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
PROCESSED_DIR = OUTPUT_DIR / "processed"
FIGURES_DIR = OUTPUT_DIR / "figures"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
METRICS_DIR = OUTPUT_DIR / "metrics"


def ensure_output_dirs() -> None:
    """Create output directories used by experiments."""
    for path in (PROCESSED_DIR, FIGURES_DIR, CHECKPOINTS_DIR, METRICS_DIR):
        path.mkdir(parents=True, exist_ok=True)
