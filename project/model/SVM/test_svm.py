# coding: UTF-8
import argparse
import sys
from pathlib import Path

import joblib

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common import paths
from common.data_utils import read_tsv
from common.metrics_utils import full_report
from common.result_utils import save_result


def main():
    parser = argparse.ArgumentParser(description="Test SVM sentiment model.")
    parser.add_argument("--checkpoint", default=str(paths.checkpoint_path("SVM", "svm.joblib")))
    parser.add_argument("--test_path", default=str(paths.WEIBO_TEST))
    parser.add_argument("--dataset_name", default="weibo")
    args = parser.parse_args()

    texts, labels = read_tsv(args.test_path)
    model = joblib.load(args.checkpoint)
    pred = model.predict(texts)
    report = full_report(labels, pred)
    result_file = save_result("SVM", args.dataset_name, {"checkpoint": args.checkpoint, **report})
    print(f"SVM test result saved to: {result_file}")
    print(report["metrics"])
    print(report["classification_report"])
    print(report["confusion_matrix"])


if __name__ == "__main__":
    main()
