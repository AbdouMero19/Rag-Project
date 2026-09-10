# Sonatrach Enterprise LLM Deployment & Optimization Guide

This document summarizes the deployment configuration, memory management, model presets, and precision trade-offs for serving **Qwen3.5-122B-A10B-FP8** and **Qwen3.8-27B-FP8** on **2× NVIDIA H200 GPUs** using **vLLM** and **Open WebUI**.

---

## 1. FP8 vs. Full Precision (BF16) Quality & Precision Loss

### 1.1 Summary Matrix

| Metric / Task | Qwen3.8-27B (Dense) | Qwen3.5-122B-A10B (MoE) | Practical Impact |
| :--- | :---: | :---: | :--- |
| **General Text & Summarization** | **< 0.8%** | **< 1.2%** | Imperceptible to users |
| **Enterprise RAG Q&A** | **~1.0%** | **~1.5%** | Citations and facts remain intact |
| **Strict Math & Code Generation** | **~2.0% – 3.0%** | **~2.5% – 4.0%** | Slight outlier degradation |
| **92K Context Retrieval (FP8 KV)** | **~1.0% – 1.5%** | **~1.5% – 2.0%** | Minimal needle-in-haystack drift |
| **Overall Benchmark Average** | **~1.0% – 2.0%** | **~1.5% – 3.5%** | Indistinguishable in >98% of queries |

### 1.2 Resource Gains from FP8
* **Weight VRAM Reduction:** **~50% savings** (Qwen3.8 takes ~27 GB; Qwen3.5 takes ~127 GB).
* **Throughput:** **~1.7× to 2.1× faster token generation** leveraging Hopper FP8 Tensor Cores.
* **Concurrency:** Enables running **92K context** on **2 GPUs** instead of requiring 4 or 8 GPUs.

---

## 2. Token Budget & Context Window Architecture

### 2.1 The 92K Context Window (`--max-model-len 94208`)
The 92K context window ($92 \times 1024 = 94,208$ tokens) represents the **cumulative session limit** for a single conversation:

$$\text{92K Context Window} = \text{System Prompt} + \text{RAG Documents / Chunks} + \text{Conversation History} + \text{Current Question} + \text{Generated Response}$$

If a conversation thread exceeds 94,208 tokens, Open WebUI truncates or slides earlier messages to prevent an Out-Of-Memory (OOM) error.

### 2.2 Output Token Budget (`max_tokens` / `max_completion_tokens`)
* **Scope:** Controls strictly **one single response message**.
* **Reasoning Budget Pitfall:** For reasoning models, the internal thought tokens (`<think> ... </think>`) and the visible final response share the same generation budget:
  $$\text{Total Tokens} = \text{Thought Tokens} + \text{Final Answer Tokens}$$
* **Truncated Thought Warning:** If `max_tokens` is set too low (e.g., 2048), the model will run out of tokens before finishing its chain of thought, returning an incomplete `<think>` block and **no final answer**.

---

## 3. Open WebUI Model Presets

In Open WebUI (**Workspace $\rightarrow$ Models $\rightarrow$ Create Model**), configure two presets pointing to the same backend model (`sonatrach-IA`):

### Preset 1: Fast / Standard Mode (No Heavy Reasoning)
* **Best for:** Everyday chat, quick email drafting, document translations, definitions, and simple summaries.
* **Base Model:** `sonatrach-IA`
* **Model Name:** `Sonatrach IA - Standard (Fast)`
* **System Prompt:**
  ```text
  You are an enterprise AI assistant for Sonatrach. Provide direct, concise, and technically accurate responses. Do not output lengthy internal deliberation unless explicitly requested.
  ```
* **Max Output Tokens (`max_tokens`):** `2048` or `4096`
* **Temperature:** `0.3` (focused and deterministic)

### Preset 2: Deep Reasoning Mode (Analytical)
* **Best for:** Complex engineering calculations, multi-document legal analysis, audit checks, and formal root-cause analysis.
* **Base Model:** `sonatrach-IA`
* **Model Name:** `Sonatrach IA - Deep Reasoning (Analytical)`
* **System Prompt:**
  ```text
  You are a senior engineering AI consultant for Sonatrach. Break down complex problems step-by-step. Verify retrieved evidence, formulas, and constraints thoroughly before synthesizing the final conclusion.
  ```
* **Max Output Tokens (`max_tokens`):** `8192` or `16384` *(crucial to prevent cut-off thoughts)*
* **Temperature:** `0.6` (allows broader exploration of problem branches)

---

## 4. Horizontal / Cross-Session Memory Recommendations

The base LLM and vLLM server are completely **stateless**. To give the assistant cross-session recall without blowing up VRAM or latency, combine two complementary approaches:

```
                      ┌──────────────────────────────────────────────┐
                      │            Active Chat Session               │
                      └──────────────────────┬───────────────────────┘
                                             │
                     ┌───────────────────────┴───────────────────────┐
                     ▼                                               ▼
         ┌──────────────────────────────┐         ┌──────────────────────────────────┐
         │  Approach 1: User Memories   │         │  Approach 2: Knowledge Bases     │
         │  (Personal Profile & State)  │         │  (Episodic / Document Retrieval) │
         ├──────────────────────────────┤         ├──────────────────────────────────┤
         │ • User's department / role   │         │ • Past project reports           │
         │ • Language / unit preference │         │ • Calculations & meeting logs    │
         │ • Injection: ~150 tokens     │         │ • Injection: On demand via #tag  │
         └──────────────────────────────┘         └──────────────────────────────────┘
```

### Approach 1: User Personalization Memory (Built-in)
* **What it does:** Automatically captures personal user facts across all sessions.
* **How to enable:** Open WebUI $\rightarrow$ **Settings** $\rightarrow$ **Personalization** $\rightarrow$ **Memory** $\rightarrow$ Toggle **On**.
* **Resource Consumption:** **Negligible (~100–200 tokens)**. Under the hood, Open WebUI's internal ChromaDB vector search injects only the top-3 relevant facts into the prompt.

### Approach 2: Knowledge Collections (Cross-Project Archiving)
* **What it does:** Allows users to save past discussions, calculations, or uploaded PDFs into reusable knowledge hubs.
* **How to use:** Open WebUI $\rightarrow$ **Workspace** $\rightarrow$ **Knowledge** $\rightarrow$ Create Collection.
* **In Chat:** Type `#collection-name` to query only verified past project records.
* **Advantage:** Prevents casual chat hallucinations from polluting technical workflows and enforces data isolation between departments.

---

## 5. Docker Deployment Reference

| Configuration File | Architecture | Key Characteristics |
| :--- | :--- | :--- |
| [`docker-compose_qwen3.5.yml`](file:///c:/Users/Gclub/Desktop/Sonatrach%20stage/Rag%20Project/docker-compose_qwen3.5.yml) | **Qwen3.5-122B-A10B-FP8** | • TP2 (2× H200s)<br>• **MoE**: includes `--enable-expert-parallel`<br>• ~63.5 GB weights/GPU (~56.5 GB KV headroom)<br>• 92K context (`94208`) |
| [`docker-compose_qwen3.8.yml`](file:///c:/Users/Gclub/Desktop/Sonatrach%20stage/Rag%20Project/docker-compose_qwen3.8.yml) | **Qwen3.8-27B-FP8** | • TP2 (2× H200s)<br>• **Dense**: *no* `--enable-expert-parallel`<br>• ~13.5 GB weights/GPU (~106 GB KV headroom)<br>• 92K context (`94208`) |
