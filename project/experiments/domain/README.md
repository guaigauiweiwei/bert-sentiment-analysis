# ChnSentiCorp分领域实验

本目录用于完成 ChnSentiCorp 数据集的分领域实验，重点评估 `ImprovedBert` 在三个子领域上的表现：

- 酒店住宿
- 笔记本电脑
- 书籍阅读

## 一键运行

```powershell
python project\experiments\domain\run_domain_experiment.py
```

如果需要手动指定权重文件：

```powershell
python project\experiments\domain\run_domain_experiment.py --checkpoint project\model\results\checkpoints\ImprovedBert\improvedbert_chnsenticorp.pt
```

## 脚本做了什么

1. 从 `project\data\cleaned_dataset\chnsenticorp\` 读取 `train/dev/test`。
2. 使用“领域关键词规则 + 弱监督文本分类”重建领域标签。
3. 导出三个领域各自的 `train/dev/test` 文件。
4. 复用现有 `ImprovedBert` 权重，对三个领域的测试集分别做评估。
5. 输出 JSON / CSV 结果，方便直接写入论文。

## 输出文件

- `output\domain_datasets\`：三个领域拆分后的数据集
- `output\domain_experiment_summary.json`：完整实验结果
- `output\domain_metrics_summary.csv`：适合制表的指标汇总
- `output\domain_assignments.csv`：每条样本的领域归属明细
