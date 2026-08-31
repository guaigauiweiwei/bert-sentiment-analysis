import json
import time

from common.paths import result_path


def save_result(model_name, dataset_name, payload):
    path = result_path(model_name, dataset_name)
    payload = dict(payload)
    payload["model"] = model_name
    payload["dataset"] = dataset_name
    payload["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def load_result(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
