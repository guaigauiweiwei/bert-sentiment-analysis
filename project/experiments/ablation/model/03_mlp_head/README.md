# 03_mlp_head

验证非线性 MLP 分类头的影响。

- 数据集: ChnSentiCorp
- 最大输入长度: 64
- 分类头: Linear(768, 256) + GELU + Linear(256, 2)
- 训练轮数: 3
- Batch size: 32
- 学习率: 2e-5
