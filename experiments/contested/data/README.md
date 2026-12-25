# 数据说明：可答性分歧研究的评估数据

核验日期：2026-12-25。数据文件不入库，放在 `D:\project\arxiv\datasets`。校验值见本页末尾。

## 用到的数据

| 数据 | 用途 | 题数 / 文档 | 每题标注者 | 可答性有分歧 | 许可 |
|---|---|---|---|---|---|
| Natural Questions dev，`nq_eval.jsonl` | 主要验证 | 1000 / 984 | 5 | 424（42.4%） | CC BY-SA 3.0（Hugging Face 数据卡） |
| 同上，`nq_debug.jsonl` | 只用于试跑 | 200 / 200 | 5 | 79（39.5%） | 同上 |
| PrivacyQA 测试集，`privacyqa_eval.jsonl` | 补充，不作验证 | 400 / 8 | 2–6 | 65（16.3%） | MIT（仓库 LICENSE） |
| QASPER | 主要验证 | 见 `../PLAN.md` | dev 多为 1–2，少数 3 | dev 75 题 | CC BY 4.0（Hugging Face 数据卡） |

来源：
- NQ：`google-research-datasets/natural_questions`，版本 `e8103d566bef4154c2c12b17c6095ec5275840cc`，论文 https://aclanthology.org/Q19-1026
- PrivacyQA：https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP ，论文 arXiv 1911.00841

## 格式

每行一题：`id, dataset, doc_id, title, question, paragraphs[{text, title}], annotations[{unanswerable, answers, evidence}]`。
每名标注者一条，不合并；`evidence` 是从 0 开始的段落下标。

- NQ 的“不可答”：该标注者没有长答案、短答案和是/否答案。
- 多个短答案用 `, ` 连成一条，与 QASPER 的处理相同。只有长答案时，`answers` 放长答案全文。
- NQ 段落取顶层候选块，整张表格或整个列表算一段；块外文字单独成段，标题文字作为 `title`。
- PrivacyQA 每个政策句子算一段。

## NQ 抽样

dev 共 7830 题，3393 题有分歧（43.3%）。只保留整篇能放进 12,000 token 提示的题（6 个模型的分词器都要放得下，预留 96 token 给输出），
按 id 排序后用种子 0 打乱，前 1000 题为评估集，再取 200 题为调试集，跳过与评估集共用文档的题。抽样不看标签。

| 说“不可答”的人数 | 0 | 1 | 2 | 3 | 4 | 5 | 合计 |
|---|---|---|---|---|---|---|---|
| dev 全部 | 2106 | 1013 | 742 | 747 | 891 | 2331 | 7830 |
| 放得下 | 1358 | 609 | 467 | 472 | 588 | 1557 | 5051 |
| 因超长排除 | 748 | 404 | 275 | 275 | 303 | 774 | 2779 |
| 评估集 | 294 | 116 | 90 | 106 | 112 | 282 | 1000 |

入选条件（每题至少 3 人，评估集至少 100 题有分歧）已满足。

## 核验结果

- 三个文件的校验值与生成时一致；NQ 每题正好 5 条标注，“不可答”的标注都没有答案和证据。
- 非是/否的答案文本都能在所标证据段落里找到：评估集 2459/2459，调试集 465/465。
- 评估集没有重复问题；与调试集没有相同的题、问题文本或 `doc_id`。
- NQ 和 PrivacyQA 的问题与 QASPER train 没有相同文本，NQ 文档标题与 QASPER train 论文标题也没有重合。只查了归一化后的完全相同，没有查近似重复。

## 写论文时要说明的局限

1. NQ 排除了 35.5% 的超长网页题，结论只适用于较短的网页。被排除题的分歧比例是 45.2%，保留题是 42.3%。
2. NQ 的 `doc_id` 按网址（含版本号）区分。评估集 984 个 `doc_id` 对应 979 个标题，有 5 个条目以两个版本出现；另有 3 个条目的不同版本分属评估集和调试集。
3. NQ 评估集 2528 条“可答”标注中，662 条（26%）的参考答案超过 40 词，多为长答案，会压低短答案的 token F1。分析可答性不受影响。
4. NQ 段落含少量维基导航和页脚文字；标点前可能有多余空格。
5. PrivacyQA 的作者删掉了占少数的“不可答”票（论文 3.2 节），所以分歧只在“多数认为不可答”一侧可见。31 题只有 2 名标注者。最长的政策（23andMe，8100 词）可能超过 12,000 token，未实测。
6. NQ 和 QASPER 发布较早，可能已进入模型的预训练数据。

## 查过但没有选用

| 数据 | 原因 |
|---|---|
| ContractNLI（607 份合同，CC BY 4.0） | 每份只有 1 套标注 |
| ConditionalQA | 发布文件只有合并后的标签；dev 285 题中不可答仅 14 题 |
| PeerQA（579 题，CC BY-NC-SA 4.0） | 由论文作者作答，论文中未见多人标注；只读了论文，没有下载 |
| Evidence Inference（MIT） | 多数题 2 名医生，但发布文件里没有“不可答”标签 |
| QuAC | dev 每题多个答案，但可答性已统一，分歧为 0 |
| TyDi QA 英文 | NQ 的备选；NQ 达标，未启用，也未统计 |

## 重新生成

```
python build_nq.py --out OUT                                  # 下载约 1.3 GB，只用 CPU
python build_privacyqa.py --csv policy_test_data.csv --out OUT
```

SHA-256：
- `nq_eval.jsonl` 6b197a9bab2ceaf4e829f5cec25b39bdcfe504337dfd40ab41c77c2fe7618381
- `nq_debug.jsonl` e11052ed921f030f75b21ad9c0a6f15981aeff16d6263801c7fc49dfa40598f4
- `privacyqa_eval.jsonl` 1c188dae0eaac93beedfb73a734e7ccd7b82255d4b64a7de6048bd64c2ee6db4
