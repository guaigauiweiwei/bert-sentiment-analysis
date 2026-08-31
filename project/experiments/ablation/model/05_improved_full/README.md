# 05_improved_full

完整 ImprovedBert 结构。

- 数据集: ChnSentiCorp
- 最大输入长度: 64
- 分类头: Dropout(0.3) + Linear(768, 256) + GELU + Dropout(0.3) + Linear(256, 2)
- 训练轮数: 3
- Batch size: 32
- 学习率: 2e-5
