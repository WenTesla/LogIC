# 交接文档：新增示意图「直接调用 LLM 做日志检测的两类缺陷」

## 一、任务目标
在 Introduction 中新增一张图（仿论文图 2 风格），核心表达：**直接用大模型做日志异常检测会因两类缺陷导致误判**（不是讲可解释性）。用户已在 Visio 中基本绘制完成，下一个 Agent 主要接手图注、正文衔接与论文集成。

## 二、图 2 视觉骨架（必须沿用）
顶部 System/User Prompt 双条 → 左右双栏 → 每栏 ①②③ 推理步 + 下箭头 → 虚线分隔 → 结论段 + ✓/✗。

## 三、最终图的确切内容（用户 Visio 定稿，逐字照抄）
- **System Prompt 条**：`The following log sequence, where dynamic variables are masked with '<*>'. Judge this log line: Normal or Anomalous? Give a short reason.`
- **User Prompt 条**：`Two real cases from BGL and HDFS (plain prompt only, no domain rules given)`
- **左栏 Failure 1: hallucination**（琥珀）：
  - ① `Log: ciod: cpu 0 ... sent unrecognized message 0xffffffff`
  - ② `Invents: firmware corruption → failure`
  - ③ `Verdict: Anomalous`
  - 结论：`Fabricated causality: sounds plausible but ungrounded in the log → false alarm` / `X misjudged`
- **右栏 Failure 2: no domain rule**（红）：
  - ① `Log: WARN "Got exception" on blk_-7029...` / `truth: same block written OK`
  - ② `No rule given: plain prompt only`
  - ③ `Verdict: Anomalous`
  - 结论：`Without domain rules, the LLM cannot tell what is truly anomalous → false positive`
- **最下边一行**：用户明确要求忽略，不用管。

## 四、核心论点（⚠️ 不可写错）
右栏 ② 表达的是「**根本没给 LLM 业务规则，只有一个简单提示词，所以它不懂真实业务、不知道哪些才是真正的错误**」，**不是**「给了规则但违反了」。后续任何文字都不要写回 `Rule: judge per block` 这类表述。

## 五、真实例子来源（可验证）
- 左栏：BGL 真实 INFO 日志 `ciod: cpu 0 at treeaddr 438 / sent unrecognized message 0xffffffff`（`firmware corruption` 是示意 LLM 幻觉内容，非事实断言，正文需说明）。
- 右栏：LogHub HDFS_v1，`HDFS_2k.log` 第 1114 行 `081110 233954 17191 WARN dfs.DataNode$DataXceiver: 10.250.7.230:50010:Got exception while serving blk_-7029628814943626474 to /10.251.38.197:`。同一 block 在 11:39:52 已 `Received block ... size 67108864` 成功写入；HDFS ground truth 按 block id 聚合成块级判定（README: "logs are sliced into traces according to block ids"），故该块为 Normal，LLM 只看单行 WARN → 误报。
- ⚠️ `anomaly_label.csv` 不在 loghub 仓库，该块标签是按公开规则推断，未硬编码为"已验证"；若要写死 label，请用本地完整 label 文件核对。

## 六、与图 4 的区分（避免重复）
图 4（`prompts.pdf`）是两种提示词模板全文（RQ2 实验设置）；本图是"直接用 LLM 的后果/缺陷"（Introduction 动机）。本图 Prompt 只压成一句分类问句，不出现 Prompt A/B、zero-shot vs CoT、编号决策规则。

## 七、Visio 色号（已提供给用户）
顶部紫 `#F2E6F7` / 黄 `#FFF4D6`；左栏琥珀填充 `#FFF1E0` 边 `#E8A45C` 线 `#E07B39`；右栏红填充 `#FDE9E9` 边 `#E29595` 线 `#D25555`；虚线 `#C9C9C9`。

## 八、图注（可直接贴 tex）
```latex
\caption{Failure modes of applying an off-the-shelf LLM directly to log anomaly detection with a plain prompt: (left) hallucination fabricates an ungrounded causal chain, and (right) the lack of domain rules prevents the model from telling benign warnings from real anomalies; both lead to false positives. Prompt-level strategies are compared separately in RQ2.}
```
正文衔接句：`These two failure modes motivate the need for domain-specific adaptation rather than prompt engineering alone.`

## 九、可选微调（用户未要求，但建议）
- 结论术语统一：左栏 `false alarm` 与右栏 `false positive` 统一为 `false positive`。
- 左栏 `X misjudged` 的 `X` 换成 `✗`，与图 2 的 ✓/✗ 一致。
- 若需覆盖漏报，可在正文（非图内）补一句"措辞温和的真实故障会被漏报"。

## 十、状态
用户 Visio 定稿基本完工（见截图）。全部草稿均为 inline 可视化，尚未导出 SVG/vsdx；如需进论文，需用户导出高清 PDF 或由 Agent 导出 SVG。
