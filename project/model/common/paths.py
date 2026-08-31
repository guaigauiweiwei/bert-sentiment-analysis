from pathlib import Path


MODEL_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODEL_ROOT.parent
ROOT = PROJECT_ROOT.parent
UNIFIED_DATA_ROOT = PROJECT_ROOT / "data" / "unified_dataset"
CLEANED_DATA_ROOT = PROJECT_ROOT / "data" / "cleaned_dataset"
DATA_ROOT = CLEANED_DATA_ROOT if CLEANED_DATA_ROOT.exists() else UNIFIED_DATA_ROOT
RESULTS_DIR = MODEL_ROOT / "results"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
FIGURE_DIR = RESULTS_DIR / "figures"

WEIBO_DIR = DATA_ROOT / "weibo"
CHNSENTICORP_DIR = DATA_ROOT / "chnsenticorp"

WEIBO_TRAIN = WEIBO_DIR / "train.txt"
WEIBO_DEV = WEIBO_DIR / "dev.txt"
WEIBO_TEST = WEIBO_DIR / "test.txt"
CHNSENTICORP_TEST = CHNSENTICORP_DIR / "test.txt"

LABEL_NAMES = ["Negative", "Positive"]

# ---------- BERT 相关目录 ----------
BERT_PROJECT = MODEL_ROOT / "BERT" / "bert-weibo-emotional-analysis"
BERT_PRETRAIN = BERT_PROJECT / "Bert-EmotionalAnalysis" / "bert_pretrain"
BERT_SAVED = BERT_PROJECT / "Bert-EmotionalAnalysis" / "saved"
IMPROVED_BERT_DIR = MODEL_ROOT / "ImprovedBert"
DEFAULT_IMPROVEDBERT_CHECKPOINT = CHECKPOINT_DIR / "ImprovedBert" / "improvedbert_weibo.pt"

# ---------- 三个实验目录（project/experiments/） ----------
EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"
ROBUSTNESS_DIR = EXPERIMENTS_ROOT / "robustness"
DOMAIN_DIR = EXPERIMENTS_ROOT / "domain"
ABLATION_DIR = EXPERIMENTS_ROOT / "ablation"

# ---------- 实验产物文件（供 Web 系统与可视化脚本读取） ----------
ROBUSTNESS_RESULTS_FILE = ROBUSTNESS_DIR / "results" / "weibo_robustness_results.json"
DOMAIN_RESULT_FILE = DOMAIN_DIR / "output" / "domain_experiment_summary.json"
DOMAIN_METRICS_FILE = DOMAIN_DIR / "output" / "domain_metrics_summary.csv"
ABLATION_SUMMARY_JSON = ABLATION_DIR / "results" / "ablation_chnsenticorp_summary.json"
ABLATION_SUMMARY_CSV = ABLATION_DIR / "results" / "ablation_chnsenticorp_summary.csv"

# ---------- Web 与论文插图 ----------
WEB_ROOT = PROJECT_ROOT / "web_app"
PICTURE_DIR = PROJECT_ROOT / "picture"


def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def result_path(model_name, dataset_name="weibo"):
    ensure_dirs()
    return RESULTS_DIR / f"{model_name}_{dataset_name}_result.json"


def checkpoint_path(model_name, suffix):
    ensure_dirs()
    model_dir = CHECKPOINT_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / suffix


def dataset_paths(dataset_name):
    dataset_dir = DATA_ROOT / dataset_name
    return {
        "train": dataset_dir / "train.txt",
        "dev": dataset_dir / "dev.txt",
        "test": dataset_dir / "test.txt",
    }
