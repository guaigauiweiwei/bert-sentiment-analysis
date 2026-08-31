import torch
from tqdm import tqdm
import time
from datetime import timedelta

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import config

PAD, CLS = '[PAD]', '[CLS]'  # padding符号, bert中综合信息符号

class Dataset(Dataset):
    def __init__(self, txt_path, config_inf=None, transform=None):  # 加载所有文件到数组
        self.config = config_inf or config.Config()
        self.contents = []
        self.labels = []
        with open(txt_path, 'r', encoding='UTF-8') as f:
            for line in tqdm(f):
                lin = line.strip()
                if not lin:
                    continue
                content, label = lin.split('\t')  # 切分为语句和标签
                self.contents.append(content)
                self.labels.append(label)
        print(txt_path)
        print("contentSize = ", len(self.contents))
        print("labelsSize = ", len(self.labels))


    def __len__(self):
        return len(self.contents)

    def __getitem__(self, idx):  # 获取单个信息算法
        token = self.config.tokenizer.tokenize(self.contents[idx])
        token = [CLS] + token
        seq_len = len(token)
        mask = []
        token_ids = self.config.tokenizer.convert_tokens_to_ids(token)
        padsize = self.config.pad_size

        if self.config.pad_size >= 1:
            if len(token) < padsize:
                mask = [1] * len(token_ids) + [0] * (padsize - len(token))
                token_ids += ([0] * (padsize - len(token)))
            else:
                mask = [1] * padsize
                token_ids = token_ids[:padsize]
                seq_len = padsize

        x = torch.LongTensor(token_ids).to(self.config.device)
        y = torch.Tensor([1-int(self.labels[idx]), int(self.labels[idx])]).to(self.config.device)
        seq_len = torch.LongTensor([seq_len]).to(self.config.device)
        mask = torch.LongTensor(mask).to(self.config.device)

        # print(seq_len)
        # print(len(x), len(seq_len), len(mask), len(y))
        return (x, seq_len, mask), y


def get_data_loader(dataset_name='weibo'):  # return trainloader and testloader
    config_inf = config.Config(dataset_name)
    data_train = Dataset(config_inf.train_path, config_inf)
    data_test = Dataset(config_inf.test_path, config_inf)
    data_dev = Dataset(config_inf.dev_path, config_inf)

    train_loader = DataLoader(data_train, batch_size=config_inf.batch_size, shuffle=True)  # , collate_fn=collate
    test_loader = DataLoader(data_test, batch_size=config_inf.batch_size, shuffle=False)  # , collate_fn=collate
    dev_loader = DataLoader(data_dev, batch_size=config_inf.batch_size, shuffle=False)
    return train_loader, dev_loader, test_loader


def get_test_data_loader(txt_path, batch_size=None, config_inf=None):
    config_inf = config_inf or config.Config()
    data_test = Dataset(txt_path, config_inf)
    return DataLoader(data_test, batch_size=batch_size or config_inf.batch_size, shuffle=False)
