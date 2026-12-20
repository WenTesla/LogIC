# Cover Letter — CMC Extended Journal Version

> 使用说明：这是一份可直接复制到投稿系统文本框或另存为 PDF 的模板。
> 方括号 `[...]` 和 "ACTION REQUIRED" 标记处需按你的实际情况填写/确认。
> 中文批注（> 引用块）仅供你阅读，提交英文版时请删除。

---

**Date:** [e.g., 20 August 2027]

**To:** Prof. Jingguo You (Kunming University of Science and Technology) and
Prof. Wei Song (Wuhan University)
Guest Editors, the Topic Collection "Data-Intelligence Empowered Information Systems"
**Journal:** Computers, Materials & Continua (CMC), Tech Science Press
**Submission Section:** TC: Data-Intelligence Empowered Information Systems

Dear Prof. You and Prof. Song,

## 1. Submission

We are submitting our manuscript entitled

> **"LogIC: Accurate and Interpretable Log Anomaly Detection with Distilled LLMs"**

for consideration as a research article in the Topic Collection "Data-Intelligence Empowered Information Systems" of *Computers, Materials & Continua*.

> ACTION REQUIRED: 若重拟了标题，此处必须与 main.tex 的 \Title{} 完全一致。

## 2. Relationship to the conference version

An early version of this work was presented at **WISA 2026** (paper **P00365**) under the same title. This submission is a **substantially extended journal version**, not a mere translation or length increase. Relative to the conference paper, the present manuscript expands the body of text by approximately 68% and reorganizes the narrative into ten sections. New material includes a dedicated related-work section, an explicit problem definition, a new figure motivating the need for domain adaptation, an additional model scale (0.6B) that delimits the lower bound of the framework, and expanded treatment of ablation, explanation faithfulness, and deployment efficiency. The conference version is explicitly cited in the manuscript (see the footnote on the first page), and the detailed differences are itemized in the Summary of Changes below.

> ACTION REQUIRED: 上面方括号里的内容要和你实际做的扩展一致——没做完就不要写。

## 3. Authorship changes (must be disclosed)

> 这一段是本信最关键的部分。原会议版作者顺序与期刊版不同，必须主动说明，否则编辑比对后发现不一致会直接质疑。

Compared with the WISA 2026 conference version, the author list and order in this journal version have been revised as follows:

| | Conference version (WISA 2026) | Journal version (this submission) |
|---|---|---|
| 1st author | Zhaojun Gu | **Bowen Zhang** |
| 2nd author | Bowen Zhang | **Chunbo Liu** |
| 3rd author | Chunbo Liu | **Zhaojun Gu** |
| Corresponding author | Chunbo Liu | Chunbo Liu (unchanged) |

The reordering reflects the substantially greater contribution of **Bowen Zhang** to the new material added in this journal version, in particular the structural reorganization, the new related-work and problem-definition sections, the additional model scale, and the extended interpretability and deployment analysis. All authors have read and approved the final manuscript and agree with the revised author order. No author has been added or removed.

> ACTION REQUIRED — 关于"增添作者"：
> 当前版本**没有新增作者**（仍是 3 人）。如果确实要增设作者，请在此段补一句：
> "Dr. [Name] ([Affiliation]) has been added as the [n]-th author, as he/she made substantial contributions to [specific new work], drafted/critical-revised the manuscript, approved the final version, and agrees to be accountable for all aspects of the work."
> 新增者必须满足 ICMJE 四条标准，且其贡献应写入正文的 Author Contributions（CRediT）。
> TSP 规定投稿后不得更换第一/通讯作者，因此名单必须在投稿前定死。

## 4. Summary of Changes

> 编辑明确要求 Cover Letter 附"改动说明（Summary of Changes）"对照清单，逐条列出新增章节、图表与实验。
> **STATUS 列**：`Done` = 已完成；`To do` = 计划扩展 but 尚未完成——投稿前必须全部变为 Done。

| # | Section / Item | Conference version | Journal version | STATUS |
|---|---|---|---|---|
| 1 | Title | Original | Unchanged | Done |
| 2 | Abstract | Original | Rewritten to reflect extended scope | Done |
| 3 | **Structure** | 5 sections (Intro, Preliminaries, Design, Experiments, Conclusion) | **10 sections**, adding standalone Related Work, Problem Definition, and separate results chapters | Done |
| 4 | **Related Work** | Scattered in Introduction | **New standalone section** with three subsections: log anomaly detection, LLM-based log analysis, KD and explainability | Done |
| 5 | **Introduction figure** | — | New figure on two failure modes of off-the-shelf LLM prompting (hallucination; missing domain rules) | Done |
| 6 | **Datasets** | BGL, Spirit (2) | HDFS added with reserved result columns; numbers pending | To do |
| 7 | **Model scale** | 2B/4B/8B | Qwen3-0.6B added, marked as not applicable (instruction-following failure) | Done |
| 8 | **QLoRA sensitivity** | Configurations listed, no results | Placeholder section for rank r∈{16,32}, alpha∈{32,64} | To do |
| 9 | **Component ablation / teacher comparison / transfer** | — | Placeholder subsections for all three studies | To do |
| 10 | **Interpretability evaluation** | 50 samples, GPT-5.2 as sole judge | Qwen3-7B relabeled to 8B; 0.6B row added; placeholders for human study, case study, faithfulness | To do |
| 11 | **Efficiency / deployment** | — | Placeholder table: inference latency, GPU memory, parameters, training time | To do |
| 12 | Conference-source statement | — | Added in \firstnote (first-page footnote) | Done |
| 13 | References | 25 | 30 (added FedXLog, Hinton 2015, Zheng 2023, Xu 2009, Zhang 2019, Sanh 2019, DeepSeek-V4.1-Flash) | Done |
| 14 | Funding statement | Incomplete NSFC name | Corrected full names + 4 grant numbers | Done |
| 15 | Format | LNCS (llncs.cls) | CMC official template (tsp.cls, Vancouver) | Done |

> 提示：第 6、8–11 项仍为 To do——这些占位实验完成后才能投稿；投稿前必须全部变为 Done。

## 5. Declarations

- This manuscript is original, has not been published previously, and is not currently under consideration for publication elsewhere.
- All authors have approved the final version and consent to submission.
- This work was supported by **National Natural Science Foundation of China (U2333201)**, **National Key R&D Program of China (2021YFF0603902)**, and **Civil Aviation Safety Capacity Building Foundation of China (PESA2024111, RJ2025039)**.
- The authors declare no conflict of interest.
- Data and code are publicly available at [LogHub URL] and [GitHub URL].

## 6. Corresponding author

**Chunbo Liu**
Information Security Evaluation Center, Civil Aviation University of China
Tianjin 300300, China
Email: cbliu@cauc.edu.cn

Sincerely,

**Bowen Zhang**
(on behalf of all authors)
[date]

---

## 附：作者顺序最终方案（供核对，不进正文）

| 顺序 | 姓名 | 单位编号 | 通讯 |
|---|---|---|---|
| 1 (一作) | Bowen Zhang（张博文） | ¹ School of Computer and Artificial Intelligence | — |
| 2 | Chunbo Liu（刘春波） | ² Information Security Evaluation Center | ✅ cbliu@cauc.edu.cn |
| 3 | Zhaojun Gu（顾兆军） | ² Information Security Evaluation Center | — |
