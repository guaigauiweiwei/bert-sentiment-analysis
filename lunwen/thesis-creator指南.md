# thesis-creator 安装与使用指南

## 安装状态

| 步骤 | 状态 |
|------|:----:|
| 克隆仓库 | 已完成 |
| Python依赖安装 | 已完成 |
| Skill注册 | 已完成 |

- **仓库位置:** `d:/biyesheji/thesis-creator/`
- **Skill位置:** `~/.claude/skills/thesis-creator/`
- **Python依赖:** jieba, synonyms, rich, click, requests, python-docx

---

## 可用功能

在Claude Code对话中直接使用以下触发语：

| 触发语 | 功能 |
|--------|------|
| `帮我降重这段文字：...` | 降重优化（同义替换、句式重构） |
| `降低这段的AIGC率：...` | 人性化改写，消除AI模板特征 |
| `用成语降重这段文字：...` | 侧重成语替换策略 |
| `检测这段文字的AIGC率` | 本地AIGC检测预估 |
| `帮我生成论文大纲` | 根据背景信息生成大纲 |
| `生成摘要` | 中英文摘要+关键词 |
| `生成图片/图表/架构图` | Mermaid/Graphviz/PlantUML图表生成 |
| `导出Word/导出文档` | Word+图片插入导出 |
| `导出PDF` | PDF格式导出 |
| `验证文献/搜索文献` | 三源搜索+DOI验证 |

---

## AIGC降低策略

| 优先级 | 策略 | 说明 |
|:------:|------|------|
| P0 | 消除模板化过渡词 | 禁用「首先…其次…最后」「此外」「综上所述」 |
| P0 | 删除冗余「的」 | 「重要的意义」→「重要意义」 |
| P0 | 句长波动制造 | 穿插短句与长句，标准差>10 |
| P1 | 主观性表达 | 「笔者认为」「据观察」 |
| P1 | 逻辑不完美感 | 转折、让步、质疑等自然瑕疵 |
| P2 | 成语替换 | 「非常重要」→「举足轻重」 |
| P3 | 近义词漂移 | 同一概念用2-3种说法 |
| P3 | 论述不对称 | 论点篇幅自然不均 |
| P3 | 引用风格波动 | 模拟人类分批写作的引用痕迹 |

---

## 可用Python脚本

| 脚本路径 | 功能 |
|----------|------|
| `scripts/aigc/detect.py` | 通用AIGC检测 |
| `scripts/aigc/technical_detect.py` | 技术论文AIGC检测 |
| `scripts/synonym_replace.py` | 同义词替换 |
| `scripts/text_analysis.py` | 文本分析（句长、词汇分布等） |
| `scripts/format_checker.py` | 论文格式规范性检查 |
| `scripts/keyword_extractor.py` | 关键词提取 |
| `scripts/document_exporter.py` | Word文档导出 |
| `scripts/merge_drafts.py` | 章节合并 |
| `scripts/reduce_workflow.py` | 完整降重工作流 |
| `scripts/reference_validator.py` | 参考文献验证 |

---

## 快速测试

可以先用以下方式测试工具是否正常：

```
# 在终端运行AIGC检测
python d:/biyesheji/thesis-creator/scripts/aigc/detect.py --help

# 或在Claude Code中说：
检测这段文字的AIGC率：[你的文本]
```
