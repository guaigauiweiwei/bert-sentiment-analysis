# 基于 BERT 的中文文本情感分析系统设计与实现

> 毕业设计项目 · 智城2202 · 陈佳强（2223040058）
>
> 以 BERT 为核心的中文文本情感分析系统：覆盖数据集清洗、五种模型训练与对比、鲁棒性/分领域/消融三类补充实验，并提供带前端展示页面的 Web 情感分析系统。

---

## ✨ 功能特性

- **五种模型对比**：SVM（TF-IDF）、CNN、BiLSTM、BERT、ImprovedBert，在微博与 ChnSentiCorp 两个数据集上统一评估（Accuracy / Precision / Recall / F1）
- **ImprovedBert 改进模型**：在 bert-base-chinese 基础上引入 `max_len=64` 输入截断、双 Dropout + GELU 激活的 MLP 分类头，显著提升中文情感分类效果
- **三类补充实验**：
  - 微博鲁棒性实验（去表情符号、重复标点归一化、去显性情绪符号、弱扰动）
  - ChnSentiCorp 分领域实验（酒店住宿 / 笔记本电脑 / 书籍阅读）
  - 消融实验（5 组递增改进配置）
- **Web 情感分析系统**：纯标准库 HTTP 后端 + 原生前端，支持文本情感分析、会话历史统计、实验结果展示与图表可视化
- **论文配套产出**：数据集统计图、模型对比图、鲁棒性折线图等（见 `project/picture/`）

## 🗂 目录结构

```text
biyesheji/
├── project/                          # 主体代码
│   ├── data/                         # 清洗后的数据集（weibo / chnsenticorp）
│   ├── data_preprocess/              # 数据格式统一、健康检查工具
│   ├── model/
│   │   ├── SVM/                      # TF-IDF + LinearSVC 基线模型
│   │   ├── CNN/                      # TextCNN 模型
│   │   ├── BiLSTM/                   # BiLSTM 模型
│   │   ├── BERT/bert-weibo-emotional-analysis/
│   │   │   ├── pytorch_pretrained/   # 内置 BERT 基础库（本地副本，无需 pip 安装）
│   │   │   └── Bert-EmotionalAnalysis/  # 预训练权重目录（需自行下载，已 gitignore）
│   │   ├── ImprovedBert/             # 改进 BERT 模型（核心）
│   │   ├── common/                   # 公共工具（路径/数据/指标/结果保存）
│   │   ├── results/                  # 实验结果 JSON、训练检查点、图表
│   │   ├── run_all_experiments.py    # 一键运行全部对比实验
│   │   ├── visualize_results.py      # 结果可视化
│   │   └── paper_visualizations.py   # 论文插图生成
│   ├── web_app/                      # Web 情感分析系统（前端 + 后端）
│   ├── experiments/                  # 补充实验（统一目录）
│   │   ├── robustness/               # 微博鲁棒性实验
│   │   ├── domain/                   # ChnSentiCorp 分领域实验
│   │   └── ablation/                 # 消融实验（01~05 五组配置）
│   └── picture/                      # 论文插图
├── lunwen/                           # 论文、任务书、开题报告
├── .gitignore                        # Git 忽略规则（模型权重/日志等不入库）
└── requirements.txt                  # Python 依赖清单
```

## 🚀 快速开始

### 1. 环境要求

| 项目         | 要求                                    |
| ------------ | --------------------------------------- |
| 操作系统     | Windows（已在 Windows 11 验证）         |
| Python       | 3.11                                    |
| 深度学习框架 | PyTorch 2.6.0（GPU 训练需要 CUDA 12.4） |
| 依赖安装     | `pip install -r requirements.txt`     |

> 已验证环境：`D:\envs\dir\bert\python.exe`（下文命令均可替换为你自己的 Python 路径）

### 2. 数据集

项目使用统一格式 `文本\t标签`（`0` = 负面，`1` = 正面）：

| 数据集            | 规模                       | 说明                                    |
| ----------------- | -------------------------- | --------------------------------------- |
| 微博评论（weibo） | 100,000 条                 | 80,000 训练 / 10,000 验证 / 10,000 测试 |
| ChnSentiCorp      | 含酒店/笔记本/书籍三个领域 | 中文情感分析公开数据集                  |

清洗后的数据位于 `project/data/cleaned_dataset/`，已可直接用于训练。如需重新清洗，使用 [data_preprocess](project/data_preprocess/) 中的格式统一与健康检查脚本。

### 3. 预训练模型权重

ImprovedBert / BERT 需要 bert-base-chinese 预训练权重，请下载后放入：

```text
project/model/BERT/bert-weibo-emotional-analysis/Bert-EmotionalAnalysis/bert_pretrain/
```

该目录已加入 `.gitignore`（约 1.6GB，不入库）。训练检查点保存在 `project/model/results/checkpoints/`，同样不入库。

### 4. 启动 Web 情感分析系统

```powershell
D:\envs\dir\bert\python.exe project\web_app\app.py --port 5000
```

浏览器访问 **http://127.0.0.1:5000**，包含五个页面：

| 页面       | 功能                                                                |
| ---------- | ------------------------------------------------------------------- |
| 系统概览   | 模型信息、运行设备、会话统计                                        |
| 文本分析   | 输入中文文本，返回情感类别（正面/负面）、置信度、正负概率与推理耗时 |
| 历史统计   | 最近分析记录、正负分布图、置信度变化图                              |
| 实验展示   | 五模型对比结果、微博鲁棒性实验结果                                  |
| 分领域分析 | ChnSentiCorp 三个领域的实验结果                                     |

> 模型首次分析时惰性加载，页面秒开。支持 GPU（cuda）与 CPU 两种推理模式。
> 如需使用 ChnSentiCorp 权重启动：追加 `--checkpoint project\model\results\checkpoints\ImprovedBert\improvedbert_chnsenticorp.pt`

## 🧪 运行实验

### 模型对比实验（五种模型 × 两个数据集）

```powershell
D:\envs\dir\bert\python.exe project\model\run_all_experiments.py
```

结果以 JSON 保存至 `project/model/results/{模型}_{数据集}_result.json`。

### 微博鲁棒性实验

```powershell
# 1. 构建扰动测试集
D:\envs\dir\bert\python.exe project\experiments\robustness\datapreprocess\build_robustness_datasets.py
# 2. 运行鲁棒性评估
D:\envs\dir\bert\python.exe project\experiments\robustness\run_weibo_robustness.py
```

### ChnSentiCorp 分领域实验

```powershell
D:\envs\dir\bert\python.exe project\experiments\domain\run_domain_experiment.py
```

输出 `project/experiments/domain/output/domain_experiment_summary.json`（Web 系统"分领域分析"页面直接读取）。

### 消融实验

```bat
project\experiments\ablation\run_all_ablation.bat
```

五组配置：`01 baseline`（max_len=32 + Linear）→ `02 maxlen64` → `03 mlp_head` → `04 mlp_dropout` → `05 improved_full`（max_len=64 + 双 Dropout MLP）。

## 📊 实验结果概览

数据来自 `project/model/results/*_result.json` 的已记录结果。

**微博数据集（weibo）**

| 模型                   | Accuracy         | F1               |
| ---------------------- | ---------------- | ---------------- |
| SVM                    | 0.9878           | 0.9877           |
| CNN                    | 0.9814           | 0.9812           |
| BiLSTM                 | 0.9826           | 0.9824           |
| BERT                   | 0.8661           | 0.8629           |
| **ImprovedBert** | **0.9466** | **0.9470** |

**ChnSentiCorp 数据集**

| 模型                   | Accuracy         | F1               |
| ---------------------- | ---------------- | ---------------- |
| SVM                    | 0.9128           | 0.9257           |
| CNN                    | 0.8808           | 0.8995           |
| BiLSTM                 | 0.8993           | 0.9142           |
| BERT                   | 0.8870           | 0.9011           |
| **ImprovedBert** | **0.9287** | **0.9402** |

**ChnSentiCorp 分领域（ImprovedBert）**

| 领域       | Accuracy | F1     |
| ---------- | -------- | ------ |
| 酒店住宿   | 0.9087   | 0.8996 |
| 笔记本电脑 | 0.9563   | 0.9570 |
| 书籍阅读   | 0.9087   | 0.9490 |

## ❓ 常见问题

| 问题                                       | 解决方法                                                                                                  |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------- |
| `当前实验要求使用GPU`                    | ImprovedBert 训练脚本强制要求 CUDA，请安装 GPU 版 PyTorch（见 requirements.txt 注释）；Web 推理不要求 GPU |
| `模型权重不存在`                         | 检查`results/checkpoints/ImprovedBert/*.pt` 是否已训练生成，或预训练权重目录是否就位                    |
| 绘图脚本报`No module named 'matplotlib'` | 已验证环境未安装 matplotlib，执行`pip install matplotlib>=3.10`                                         |
| 网页打不开                                 | 确认服务已启动且端口未被占用，可用`--port 8080` 换端口                                                  |
| 中文乱码                                   | 数据集与代码均为 UTF-8 编码，请勿用 GBK 编码编辑器改动                                                    |

## 📚 相关文档

- 毕业论文：[lunwen/2223040058_陈佳强_智城2202_基于BERT的中文文本情感分析系统设计与实现.docx](lunwen/2223040058_陈佳强_智城2202_基于BERT的中文文本情感分析系统设计与实现.docx)
- 任务书与开题报告：[lunwen/](lunwen/)
- 论文插图：[project/picture/](project/picture/)
- 各子模块详细说明：见对应目录下的 `README.md`
