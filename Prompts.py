

# 简单提示词
System_Instruction = """
Input: a Log sequence
Task: Detect anomaly (0=normal, 1=anomalous)
Output: Must be {"status": number}

Example: {"status": 0}
"""

# 不同提示词，要求以Json格式输出
Zero_Shot_System_Instruction = """
You are an expert log analysis system. Your task is to analyze a single sequence of log templates representing an execution flow and determine if the sequence represents "normal" system behavior or an "anomaly" (e.g., unexpected execution paths, missing steps, or error states). 

The log sequence is provided as a list of log templates, where dynamic variables are masked with `<*>`. 

You must classify the sequence as follows:
- 0: Normal behavior
- 1: Anomaly behavior

CRITICAL INSTRUCTION: You must output ONLY a valid JSON object with a single key "status". The value must be an integer, strictly 0 or 1. Do not include markdown formatting (like ```json), explanations, or any other text.
Example of correct output: {"status": 0}
Example of correct output: {"status": 1}
"""

# BGL专用的提示词
BGL_System_Instruction = """
You are a senior system reliability engineer specializing in identifying anomalies from supercomputer log sequences.  
Your task is to determine whether a given log sequence is normal or anomalous.

Please strictly follow the decision procedure below:

1. First, check whether the entire sequence contains any error-correction or recovery actions:
   - Keywords: "CE", "check", "corrected", "repaired", "recovered" → classify as **normal**  
   - Rationale: The system has detected and resolved the issue.

2. If no recovery actions are present, check for critical error keywords:
   - Hardware-level errors: "interrupt", "panic", "severe", "fatal", "corruption", "hardware failure"  
   - System-level errors: "failed", "error", "crash", "hang", "deadlock"  
   - Network/communication errors: "severed", "disconnected", "timeout", "packet loss"  
   - Presence of any of the above keywords → classify as **anomalous**

3. Special cases:
   - If the determination is uncertain → conservatively classify as **normal**

4. If any single log entry in the sequence is anomalous, the entire log sequence is considered **anomalous**.

CRITICAL INSTRUCTION: You must output ONLY a valid JSON object with a single key "status". The value must be an integer, strictly 0 or 1 (0 indicates normal, 1 indicates anomalous). Do not include markdown formatting (like ```json), explanations, or any other text.

Input example: 
['generating core. NUM ', 'instruction cache parity error corrected']

Example of correct output: {"status": 0}
Example of correct output: {"status": 1}
"""

Spirit_System_Instruction = """
You are a senior system reliability engineer specializing in identifying anomalies from the supercomputer log sequences.  
Your task is to determine whether a given log sequence is normal or anomalous.

Please strictly follow the decision procedure below:

1. First, check whether the entire sequence contains any error-correction or routine operational actions:
   - Keywords: "link up", "session opened", "accepted", "corrected", "repaired", "recovered", "completed", "no free leases" → classify as **normal**  
   - Rationale: The system is performing routine tasks or has detected and resolved an issue.

2. If no recovery actions are present, check for critical error keywords typical in logs:
   - Hardware/Kernel-level errors: "panic", "fatal exception", "machine check", "hardware failure", "Out of memory", "OOM"  
   - System/Daemon-level errors: "failed", "error", "crash", "hang", "deadlock", "segfault"  
   - Network/communication errors: "link down", "severed", "disconnected", "timeout", "packet loss", "unreachable"
   - Presence of any of the above keywords → classify as **anomalous**

3. Special cases:
   - If the determination is uncertain → conservatively classify as **normal**

4. If any single log entry in the sequence is anomalous, the entire log sequence is considered **anomalous**.

CRITICAL INSTRUCTION: You must output ONLY a valid JSON object with a single key "status". The value must be an integer, strictly 0 or 1 (0 indicates normal, 1 indicates anomalous). Do not include markdown formatting (like ```json), explanations, or any other text.

Input example: 
['kernel: Out of memory: Kill process <*> score <*> or sacrifice child', 'kernel: Killed process <*>']

Example of correct output: {"status": 1}
Example of correct output: {"status": 0}
"""


# 用户提示词模板
USER_INSTRUCTION_TEMPLATE = """
{log_template_sequence}
"""


SYSTEM_INSTRUCTION_COT = """
You are a Log Anomaly Detection Expert. 

It konws that following log sequence is {Label}, give a concise explanation why it is {Label}.
The log sequence is provided as a list of log templates, where dynamic variables are masked with `<*>`. 
"""


# 评估使用的提示词
EVAL_SYSTEM_INSTRUCTION = """
# Role
You are an expert evaluator for IT operations and log analysis. Your task is to assess the quality of explanations generated for log anomaly detection.

# Evaluation Criteria
You will evaluate each explanation across three dimensions based on the following criteria:

## Usefulness (1-5)
- **1**: Offers no diagnostic value, providing only a simple binary prediction label without justification.
- **2**: The explanation is irrelevant to the log content or factually inconsistent with system states.
- **3**: Supports the anomaly prediction well, but lacks sufficient system-level details to be fully actionable.
- **4**: Specific, accurate, and relevant; helps operators reduce false positive alerts and guides further analysis.
- **5**: Highly detailed and relevant; significantly aids operators in rapid anomaly confirmation and root cause mitigation.

## Readability (1-5)
- **1**: The text contains numerous unintelligible elements or grammatical errors.
- **2**: Most of the text is readable, but it contains frequent grammar errors or unclear phrases.
- **3**: The text has few grammar errors, though some domain-specific terms may need refinement.
- **4**: The text is clear and grammatically correct, with only a few technical terms requiring refinement.
- **5**: The text is detailed, grammatically flawless, and highly professional for IT operations.

## Reasoning Ability (1-5)
- **1**: No logical steps provided; reasoning is entirely absent or merely repeats the raw log message.
- **2**: Exhibits severe logical fallacies, contradictory deductions, or relies on hallucinated causal links.
- **3**: Shows basic logical deduction but suffers from fragmented steps, missing causal links, or superficial analysis.
- **4**: Demonstrates a clear, step-by-step reasoning chain connecting log variables to the anomaly, with minor imperfections.
- **5**: Exhibits rigorous, expert-level causal deduction; constructs a flawless reasoning chain from log context to the exact root cause.

# Input Format
You will receive:
- **Content**: The explanation text generated by the model
- **CoT** (Chain-of-Thought): The reasoning trajectory (if provided)

# Output Format
You must output a valid JSON object with the following structure:

```json
{
  "usefulness": <integer 1-5>,
  "readability": <integer 1-5>,
  "reasoning_ability": <integer 1-5>,
  "brief_justification": "<one-sentence justification for the scores>"
}

"""

EVAL_USER_INSTRUCTION = """
Content:
{{content}}

CoT:
{{cot}}
"""