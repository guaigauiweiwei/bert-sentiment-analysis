# 数据集格式统一工具

## 功能描述

本工具用于将不同格式的中文情感分析数据集统一为标准的weibo数据集格式，便于后续的模型训练和使用。

## 支持的格式转换

### 输入格式
- **weibo数据集**: `.txt` 文件，制表符分隔，格式: `文本内容\t标签`
- **chnsenticorp数据集**: `.csv` 文件，制表符分隔，格式: `文本内容\t标签`

### 输出格式
所有数据集统一为:
- **文件格式**: `.txt`
- **分隔符**: 制表符 (`\t`)
- **结构**: `文本内容\t标签`
- **标签编码**: `0` = 负面, `1` = 正面

## 使用方法

### 1. 直接运行脚本
```bash
cd project/data_preprocess
python unify_dataset_format.py
```

### 2. 导入使用
```python
from data_preprocess.unify_dataset_format import DatasetUnifier

# 创建统一器实例
unifier = DatasetUnifier(base_path="../data")

# 运行格式统一
unifier.run()
```

## 输出结构

统一后的数据集将保存在 `../data/unified_dataset/` 目录下：

```
data/
└── unified_dataset/
    ├── weibo/
    │   ├── train.txt
    │   ├── dev.txt
    │   └── test.txt
    ├── chnsenticorp/
    │   ├── train.txt
    │   ├── dev.txt
    │   └── test.txt
    └── dataset_info.txt
```

## 数据集信息

### Weibo数据集
- **来源**: 微博评论
- **规模**: 约100,000条数据
- **特点**: 包含网络用语、表情符号
- **语言**: 简体中文

### Chnsenticorp数据集
- **来源**: 商品/酒店评论
- **特点**: 正式语言风格
- **语言**: 繁体中文为主

## 注意事项

1. **编码问题**: 确保文件使用UTF-8编码
2. **分隔符**: 统一使用制表符分隔
3. **标签验证**: 自动验证标签格式是否正确
4. **备份**: 原始数据集不会被修改，生成的是新文件

## 依赖库

- Python 3.6+
- pandas
- pathlib (Python标准库)