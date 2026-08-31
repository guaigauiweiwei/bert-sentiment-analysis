# coding: UTF-8
import subprocess
import sys

from common import paths


MODEL_ROOT = paths.MODEL_ROOT

EXPERIMENTS = [
    ("BERT", MODEL_ROOT / "BERT" / "bert-weibo-emotional-analysis" / "main.py"),
    ("ImprovedBert", MODEL_ROOT / "ImprovedBert" / "improvedbert.py"),
    ("BiLSTM", MODEL_ROOT / "BiLSTM" / "bilstm.py"),
    ("CNN", MODEL_ROOT / "CNN" / "cnn.py"),
    ("SVM", MODEL_ROOT / "SVM" / "svm.py"),
]


def run_script(model_name, script_path):
    print("=" * 80)
    print(f"Running {model_name}: {script_path}")
    subprocess.run([sys.executable, str(script_path)], cwd=str(script_path.parent), check=True)


def main():
    for model_name, script_path in EXPERIMENTS:
        run_script(model_name, script_path)
    print("=" * 80)
    print("All experiments finished. JSON results are saved in project/model/results.")


if __name__ == "__main__":
    main()
