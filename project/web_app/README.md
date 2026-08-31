# 基于Bert的情感分析系统

本模块是毕业设计中的系统实现部分，前端采用左侧导航的多页面布局，后端部署 `ImprovedBert` 模型完成中文文本情感分析，并展示历史统计、实验结果和分领域实验结果。

## 功能

- `系统概览`：展示系统简介、当前模型、运行设备和会话统计
- `文本分析`：输入中文文本并输出情感分类结果、置信度、正负概率和推理耗时
- `历史统计`：展示最近分析记录、正负情感分布图和置信度变化图
- `实验展示`：展示模型对比实验结果和微博鲁棒性实验结果
- `分领域分析`：展示 ChnSentiCorp 在酒店住宿、笔记本电脑、书籍阅读三个领域上的实验结果

## 运行环境

建议使用你当前项目已经验证过的 Python 环境运行，例如：

```text
D:\envs\dir\bert\python.exe
```

该环境需要能够导入 `torch`、`pytorch_pretrained` 等依赖，并能访问项目中的模型权重文件。

## 启动方式

在项目根目录执行：

```powershell
D:\envs\dir\bert\python.exe project\web_app\app.py --port 5000
```

启动后在浏览器访问：

```text
http://127.0.0.1:5000
```

## 默认模型

系统默认加载：

```text
project\model\results\checkpoints\ImprovedBert\improvedbert_weibo.pt
```

如果你希望系统使用 ChnSentiCorp 权重，可以这样启动：

```powershell
D:\envs\dir\bert\python.exe project\web_app\app.py --port 5000 --checkpoint project\model\results\checkpoints\ImprovedBert\improvedbert_chnsenticorp.pt
```

## 页面说明

### 1. 系统概览

用于展示系统名称、模型状态、运行设备、最大输入长度和当前会话统计信息。

### 2. 文本分析

用户在此页面输入中文文本，点击“开始分析”后，系统会返回：

- 情感类别：正面 / 负面
- 分类置信度
- 正面概率
- 负面概率
- 推理耗时

### 3. 历史统计

用于展示当前会话中的：

- 最近分析记录
- 正负情感分布图
- 最近置信度变化图

### 4. 实验展示

用于展示第四章中的关键实验结果：

- SVM、CNN、BiLSTM、BERT、ImprovedBert 在 Weibo 与 ChnSentiCorp 上的对比结果
- 微博鲁棒性实验中的 F1 变化结果

### 5. 分领域分析

用于展示 ChnSentiCorp 分领域实验结果，包括：

- 酒店住宿
- 笔记本电脑
- 书籍阅读

页面会展示每个领域的样本统计与主要评价指标，并给出三个领域的 F1 柱状图。

## 相关结果文件

系统中的实验展示和分领域分析页面会读取以下结果文件：

- `project\model\results\*_result.json`
- `project\experiments\robustness\results\weibo_robustness_results.json`
- `project\experiments\domain\output\domain_experiment_summary.json`

因此，在运行系统前，请确保这些实验结果文件已经生成。
