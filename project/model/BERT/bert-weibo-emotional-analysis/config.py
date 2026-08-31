import time
from pathlib import Path

import torch
from pytorch_pretrained import BertModel, BertTokenizer

class Config(object):
    """配置参数"""
    def __init__(self, dataset_name='weibo'):
        self.model_dir = Path(__file__).resolve().parent
        self.project_dir = self.model_dir.parents[2]
        self.unified_data_dir = self.project_dir / 'data' / 'unified_dataset'
        self.cleaned_data_dir = self.project_dir / 'data' / 'cleaned_dataset'
        self.active_data_dir = self.cleaned_data_dir if self.cleaned_data_dir.exists() else self.unified_data_dir
        self.dataset_name = dataset_name
        self.data_dir = self.active_data_dir / self.dataset_name
        self.weibo_data_dir = self.active_data_dir / 'weibo'
        self.chnsenticorp_data_dir = self.active_data_dir / 'chnsenticorp'

        self.train_path = str(self.data_dir / 'train.txt')                     # 训练集
        self.dev_path = str(self.data_dir / 'dev.txt')                         # 验证集
        self.test_path = str(self.data_dir / 'test.txt')                       # 测试集
        self.weibo_test_path = str(self.weibo_data_dir / 'test.txt')            # weibo测试集
        self.chnsenticorp_test_path = str(self.chnsenticorp_data_dir / 'test.txt') # chnsenticorp测试集
        self.class_list = ['Negative', 'Positive']                                # 类别名单
        self.save_dir = self.model_dir / 'Bert-EmotionalAnalysis' / 'saved'
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_path = str(self.save_dir / (str(int(time.time())) + '.ckpt')) # 模型训练结果
        self.require_gpu = True                                             # 实验要求使用GPU
        if self.require_gpu and not torch.cuda.is_available():
            raise EnvironmentError('当前实验配置要求使用GPU，但PyTorch未检测到可用CUDA设备。')
        self.device = torch.device('cuda')                                  # 设备

        self.require_improvement = 1000                                 # 若超过1000batch效果还没提升，则提前结束训练
        self.num_classes = len(self.class_list)                         # 类别数
        self.num_epochs = 3                                             # epoch数
        self.batch_size = 128                                          # mini-batch大小128
        self.pad_size = 32                                              # 每句话处理成的长度(短填长切)
        self.learning_rate = 5e-5                                       # 学习率
        self.bert_path = str(self.model_dir / 'Bert-EmotionalAnalysis' / 'bert_pretrain')
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.hidden_size = 768
