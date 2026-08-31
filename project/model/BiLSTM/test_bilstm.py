# coding: UTF-8
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parent))

from common import paths
from common.torch_text_runner import test_text_model
from bilstm import MODEL_NAME, model_factory


def main():
    parser = argparse.ArgumentParser(description="Test BiLSTM sentiment model.")
    parser.add_argument("--checkpoint", default=str(paths.checkpoint_path(MODEL_NAME, "bilstm.pt")))
    parser.add_argument("--test_path", default=str(paths.WEIBO_TEST))
    parser.add_argument("--dataset_name", default="weibo")
    args = parser.parse_args()
    test_text_model(MODEL_NAME, model_factory, args.checkpoint, args.test_path, args.dataset_name)


if __name__ == "__main__":
    main()
