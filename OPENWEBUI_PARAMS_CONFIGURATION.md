# Open WebUI Model Presets & Hyperparameter Configuration Guide

This document provides the step-by-step instructions for configuring **Fast** and **Deep Reasoning** model presets in the **Open WebUI Admin Panel** for both **Qwen3.5-122B-A10B-FP8** and **Qwen3.8-27B-FP8**.

---

## 1. Parameter Reference Cards

### 1.1 Qwen3.5-122B-A10B-FP8 (MoE Model)

#### Preset 1: `sonatrach-122b-fast` (Standard / Non-Thinking)
* **Best for:** Everyday chat, document summarization, translations, and fast RAG lookups.
* **System Prompt:**
  ```text
  You are an enterprise AI assistant for Sonatrach. Provide direct, factual, and concise answers without unnecessary preamble or chain-of-thought.
  ```
* **Parameters:**
  * **Temperature:** `0.7`
  * **Top P:** `0.80`
  * **Top K:** `20`
  * **Min P:** `0.0`
  * **Presence Penalty:** `1.5` *(prevents repeating sentences from uploaded PDFs)*
  * **Repeat Penalty:** `1.0`
  * **Max Output Tokens:** `2048` or `4096`

---

#### Preset 2: `sonatrach-122b-reasoning` (Precise Thinking Mode)
* **Best for:** Engineering calculations, pipeline physics, chemical formulas, and risk assessments.
* **System Prompt:**
  ```text
  You are a senior petroleum and systems engineer for Sonatrach. Analyze complex technical problems step-by-step. Show all your calculations, verify assumptions, and conduct a risk assessment before presenting your conclusions.
  ```
* **Parameters:**
  * **Temperature:** `0.6` *(focused, high precision for technical derivations)*
  * **Top P:** `0.95` *(allows exploring solution branches)*
  * **Top K:** `20`
  * **Min P:** `0.0`
  * **Presence Penalty:** `0.0` *(CRITICAL: allows repeating formula variables without hallucination)*
  * **Repeat Penalty:** `1.0`
  * **Max Output Tokens:** `8192` or `16384` *(gives room for `<think>` tokens)*

---

### 1.2 Qwen3.8-27B-FP8 (Dense Model)

#### Preset 1: `sonatrach-27b-fast` (Standard / Non-Thinking)
* **Best for:** Fast general Q&A and high-concurrency document processing.
* **System Prompt:**
  ```text
  You are an enterprise AI assistant for Sonatrach. Provide direct, factual, and concise answers.
  ```
* **Parameters:**
  * **Temperature:** `0.7`
  * **Top P:** `0.80`
  * **Top K:** `20`
  * **Min P:** `0.0`
  * **Presence Penalty:** `1.5`
  * **Repeat Penalty:** `1.0`
  * **Max Output Tokens:** `2048` or `4096`

---

#### Preset 2: `sonatrach-27b-reasoning` (Thinking Mode)
* **Best for:** Multi-step analytical questions and complex document synthesis.
* **System Prompt:**
  ```text
  You are an engineering consultant for Sonatrach. Think through the problem thoroughly step-by-step before producing your final answer.
  ```
* **Parameters:**
  * **Temperature:** `1.0` *(or `0.7` for strict math/coding)*
  * **Top P:** `0.95`
  * **Top K:** `20`
  * **Min P:** `0.0`
  * **Presence Penalty:** `0.0`
  * **Repeat Penalty:** `1.0`
  * **Max Output Tokens:** `8192` or `16384`

---

## 2. Why These Parameters Matter

* **Why Presence Penalty is `0.0` in Reasoning vs `1.5` in Fast:**
  * In standard chat, a presence penalty of `1.5` discourages the model from repeating words.
  * In **Reasoning / Math**, setting presence penalty $> 0$ breaks calculations! The model must repeatedly refer to variables ($P_1, P_2, \Delta H, \text{cSt}$). If penalized for reusing symbols, the model will invent incorrect numbers or distort formulas.
* **Why Top P is `0.80` in Fast vs `0.95` in Reasoning:**
  * `0.80` cuts off lower-probability tokens, keeping answers concise and factual.
  * `0.95` gives the model the creative latitude to evaluate alternative reasoning paths inside its thought chain.

---

## 3. Step-by-Step Configuration in Open WebUI Admin Panel

Follow these steps to create each preset in Open WebUI:

```
Open WebUI Sidebar
  └── Workspace
        └── Models
              └── Click "+ (Add Model)"
```

### Step 1: Set Model Identity & System Prompt
1. Go to **Workspace** $\rightarrow$ **Models** $\rightarrow$ Click **`+`**.
2. **Name**: Enter a user-friendly display name (e.g. `Sonatrach 122B (Fast)`).
3. **Model ID**: Enter the programmatic identifier (e.g. `sonatrach-122b-fast`).
4. **Base Model**: Select your active backend container (`sonatrach-IA` or `vllm`).
5. **System Prompt**: Paste the corresponding system prompt from Section 1 above.

---

### Step 2: Open "Model Params" (Advanced Parameters)
Scroll down to the **Model Params** section. If parameters are hidden, click the **Advanced Parameters** toggle.

Map the values to the exact Open WebUI fields:

| Target Setting | Open WebUI Field Name | Fast Mode Value | Reasoning Mode Value |
| :--- | :--- | :---: | :---: |
| **Temperature** | **Temperature** (Slider/Input) | `0.7` | `0.6` *(122B)* or `1.0` *(27B)* |
| **Top P** | **Top P** (Slider/Input) | `0.80` | `0.95` |
| **Top K** | **Top K** (Input) | `20` | `20` |
| **Min P** | **Min P** (Input) | `0.0` | `0.0` |
| **Presence Penalty** | **Presence Penalty** (Slider/Input) | `1.5` | `0.0` |
| **Repeat Penalty** | **Repeat Penalty** (Slider/Input) | `1.0` | `1.0` |
| **Max Output Tokens** | **Max Output Tokens** (Input) | `2048` or `4096` | `8192` or `16384` |

---

### Step 3: Save and Repeat
1. Click **Save** at the bottom of the page.
2. Repeat for each of the presets you plan to benchmark:
   * `sonatrach-122b-fast`
   * `sonatrach-122b-reasoning`
   * `sonatrach-27b-fast`
   * `sonatrach-27b-reasoning`

---

## 4. Validating with `benchmark.py`

Once saved in Open WebUI, run the automated benchmark. Open WebUI will inject these exact parameters into every request automatically:

```bash
# Benchmark Qwen 3.5 (122B) Presets
python benchmark.py \
  --base-url http://localhost:3000/api \
  --api-key sk-your-openwebui-api-key \
  --model-fast sonatrach-122b-fast \
  --model-reasoning sonatrach-122b-reasoning

# Benchmark Qwen 3.8 (27B) Presets
python benchmark.py \
  --base-url http://localhost:3000/api \
  --api-key sk-your-openwebui-api-key \
  --model-fast sonatrach-27b-fast \
  --model-reasoning sonatrach-27b-reasoning
```
