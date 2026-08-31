# coding: UTF-8
import argparse
import sys
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common import paths
from common.data_utils import read_tsv
from common.metrics_utils import full_report
from common.result_utils import save_result


MODEL_NAME = "SVM"


def build_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 2), max_features=60000)),
        ("svm", LinearSVC(C=1.0, class_weight="balanced", random_state=1)),
    ])


def train_and_evaluate(dataset_name="weibo"):
    paths.ensure_dirs()
    dataset_files = paths.dataset_paths(dataset_name)
    train_texts, train_labels = read_tsv(dataset_files["train"])
    test_texts, test_labels = read_tsv(dataset_files["test"])

    model = build_model()
    start_time = time.time()
    model.fit(train_texts, train_labels)
    train_seconds = time.time() - start_time

    model_file = paths.checkpoint_path(MODEL_NAME, "svm.joblib")
    joblib.dump(model, model_file)

    pred = model.predict(test_texts)
    report = full_report(test_labels, pred)
    payload = {
        "checkpoint": str(model_file),
        "train_time_seconds": train_seconds,
        **report,
    }
    result_file = save_result(MODEL_NAME, dataset_name, payload)

    print(f"{MODEL_NAME} result saved to: {result_file}")
    print(report["metrics"])
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate SVM sentiment model.")
    parser.add_argument("--dataset", default="weibo", choices=["weibo", "chnsenticorp"])
    args = parser.parse_args()
    train_and_evaluate(args.dataset)
