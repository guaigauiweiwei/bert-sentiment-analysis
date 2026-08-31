# coding: UTF-8
import argparse
from pathlib import Path
import sys
import time

import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))

import bert_model
import config
import dataloader
import train
from common.result_utils import save_result


def find_latest_checkpoint(save_dir):
    ckpt_files = sorted(Path(save_dir).glob('*.ckpt'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not ckpt_files:
        raise FileNotFoundError(f'未在模型保存目录中找到.ckpt文件: {save_dir}')
    return str(ckpt_files[0])


def evaluate_dataset(model, dataset_name, dataset_path, config_inf):
    print('=' * 80)
    print(f'测试数据集: {dataset_name}')
    print(f'测试文件: {dataset_path}')

    test_loader = dataloader.get_test_data_loader(dataset_path, config_inf=config_inf)
    start_time = time.time()
    test_loss, metric_values, test_report, test_confusion = train.evaluate(model, test_loader, test=True)
    time_dif = time.time() - start_time

    print('Test Loss: {0:>5.4f}'.format(test_loss))
    print('Accuracy:           {0:>8.4%}'.format(metric_values['accuracy']))
    print('Precision:          {0:>8.4%}'.format(metric_values['precision']))
    print('Recall:             {0:>8.4%}'.format(metric_values['recall']))
    print('F1-score:           {0:>8.4%}'.format(metric_values['f1']))
    print('Macro Precision:    {0:>8.4%}'.format(metric_values['macro_precision']))
    print('Macro Recall:       {0:>8.4%}'.format(metric_values['macro_recall']))
    print('Macro F1-score:     {0:>8.4%}'.format(metric_values['macro_f1']))
    print('Weighted Precision: {0:>8.4%}'.format(metric_values['weighted_precision']))
    print('Weighted Recall:    {0:>8.4%}'.format(metric_values['weighted_recall']))
    print('Weighted F1-score:  {0:>8.4%}'.format(metric_values['weighted_f1']))
    print('Precision, Recall and F1-Score:')
    print(test_report)
    print('Confusion Matrix:')
    print(test_confusion)
    print('Time usage: {0:.2f}s'.format(time_dif))
    result = {
        'checkpoint': str(config_inf.current_checkpoint),
        'loss': float(test_loss),
        'metrics': metric_values,
        'classification_report': test_report,
        'confusion_matrix': test_confusion.tolist(),
        'time_usage_seconds': time_dif,
    }
    result_file = save_result('BERT', dataset_name, result)
    print(f'Result saved to: {result_file}')


def main():
    parser = argparse.ArgumentParser(description='BERT模型独立测试脚本，仅评估weibo和chnsenticorp测试集。')
    parser.add_argument('--checkpoint', type=str, default=None, help='指定要加载的BERT模型权重.ckpt文件')
    args = parser.parse_args()

    config_inf = config.Config()
    checkpoint_path = args.checkpoint or find_latest_checkpoint(config_inf.save_dir)
    config_inf.current_checkpoint = checkpoint_path

    print(f'使用设备: {config_inf.device}')
    print(f'加载模型权重: {checkpoint_path}')

    model = bert_model.Model(config_inf.bert_path, config_inf.hidden_size, config_inf.num_classes).to(config_inf.device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=config_inf.device))
    model.eval()

    evaluate_dataset(model, 'weibo', config_inf.weibo_test_path, config_inf)
    evaluate_dataset(model, 'chnsenticorp', config_inf.chnsenticorp_test_path, config_inf)


if __name__ == '__main__':
    main()
