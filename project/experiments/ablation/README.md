# BERT 消融实验

本目录用于第四章 4.4 的 ChnSentiCorp 消融实验。

统一实验设置：

- 数据集：ChnSentiCorp
- 训练轮数：3
- Batch size：32
- 学习率：2e-5
- Warmup：0.05
- 优化器：BertAdam
- 预训练模型：`project/model/BERT/bert-weibo-emotional-analysis/Bert-EmotionalAnalysis/bert_pretrain`

实验组：

| 编号 | 实验组 | 设置 |
|---|---|---|
| 01 | baseline | max_len=32 + Linear 分类头 |
| 02 | maxlen64 | max_len=64 + Linear 分类头 |
| 03 | mlp_head | max_len=64 + MLP 分类头 |
| 04 | mlp_dropout | max_len=64 + 单 Dropout MLP 分类头 |
| 05 | improved_full | max_len=64 + 双 Dropout MLP 分类头 |

运行：

```bat
project\experiments\ablation\run_all_ablation.bat
```

输出：

- 每组 checkpoint 和 JSON：`project/experiments/ablation/results/<variant_id>/`
- 汇总表：`project/experiments/ablation/results/ablation_chnsenticorp_summary.csv`
- 日志：`project/experiments/ablation/logs/`
