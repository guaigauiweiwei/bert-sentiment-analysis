# 04_mlp_dropout

验证 Dropout 对 MLP 分类头泛化能力的影响。

- 数据集: ChnSentiCorp
- 最大输入长度: 64
- 分类头: Dropout(0.3) + Linear(768, 256) + GELU + Linear(256, 2)
- 训练轮数: 3
- Batch size: 32
- 学习率: 2e-5
