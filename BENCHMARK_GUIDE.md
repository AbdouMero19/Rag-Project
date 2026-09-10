# Sonatrach Enterprise LLM Benchmarking Guide

This guide describes the design, execution, and output formats of the **Sonatrach LLM Benchmarking Suite** ([`benchmark.py`](file:///c:/Users/Gclub/Desktop/Sonatrach%20stage/Rag%20Project/benchmark.py)).

---

## 1. Overview & Architectural Design

The benchmarking script is designed to validate LLM inference deployments (**Qwen3.5-122B-A10B-FP8** and **Qwen3.8-27B-FP8**) across simulated concurrent user loads on **NVIDIA H200 GPUs**.

### Zero Client-Side Override Philosophy
Unlike traditional benchmarking tools that hardcode parameters inside HTTP requests, this suite **does not send `max_tokens`, `temperature`, or `system_prompt` in the payload**:
* The script sends clean, realistic enterprise prompts directly to the **Model ID** you choose.
* **Open WebUI enforces 100% of the parameters** you configured in the Admin Panel (system prompt, temperature, token limit, top_p).
* This guarantees that your benchmark results match the exact production experience of real users.

---

## 2. Metrics Collected & Measured

### 2.1 Latency & Throughput Metrics (Real-time Stream Analysis)
* **Time To First Token (TTFT)**: Latency from request dispatch until the first token chunk arrives via Server-Sent Events (SSE). Measures prompt prefill speed.
* **Time Per Output Token (TPOT)**: Inter-token generation latency ($(\text{Total Latency} - \text{TTFT}) / (\text{Tokens} - 1)$) in milliseconds.
* **User Tok/sec**: Generation speed experienced by an individual user stream.
* **Cluster Gen Tok/sec**: Aggregate generation throughput across all GPUs simultaneously ($\text{Total Generated Tokens} / \text{Test Duration}$).
* **Percentiles Calculated**: **`p50`** (median), **`p80`**, **`p95`**, **`p99`**, **`mean`**, **`min`**, and **`max`**.

### 2.2 Hardware & Thermal Telemetry (Background `nvidia-smi` Polling)
* **GPU Utilization %**: Average and peak load per GPU.
* **VRAM Consumption**: Average used, peak used, and total headroom (GB).
* **GPU Temperature**: Continuous thermal monitoring (°C) to evaluate cooling stability during sustained 64/128-user bursts.

---

## 3. Open WebUI Admin Panel Setup

Before running the benchmark, configure the two model presets in Open WebUI:

### Step 1: Create the Presets in Open WebUI
Log into Open WebUI as Admin $\rightarrow$ **Workspace** $\rightarrow$ **Models** $\rightarrow$ **Create Model**:

1. **Preset 1: Fast Mode**
   * **Model Name / ID**: `sonatrach-IA-fast`
   * **Base Model**: Select your active backend model (`sonatrach-IA`)
   * **System Prompt**: *"Provide direct, factual, and concise answers without preamble."*
   * **Temperature**: `0.3`
   * **Max Output Tokens**: `2048` or `4096`

2. **Preset 2: Deep Reasoning Mode**
   * **Model Name / ID**: `sonatrach-IA-reasoning`
   * **Base Model**: Select your active backend model (`sonatrach-IA`)
   * **System Prompt**: *"You are a senior petroleum engineer. Analyze complex engineering problems step-by-step. Show all calculations and risk assessments before concluding."*
   * **Temperature**: `0.6`
   * **Max Output Tokens**: `8192` or `16384` *(crucial to prevent cut-off `<think>` blocks)*

### Step 2: Generate an API Key
In Open WebUI: Click your avatar at the bottom-left $\rightarrow$ **Settings** $\rightarrow$ **Account** $\rightarrow$ **API Keys** $\rightarrow$ Click **Create New Key** (e.g., `sk-xxxxxxxx`).

---

## 4. How to Run the Benchmark

### 4.1 Install Prerequisites
```bash
pip install -r requirements.txt
```

### 4.2 Standard Run (Open WebUI with Presets)
Runs both presets across **1, 4, 16, 32, 64, and 128** concurrent users:
```bash
python benchmark.py \
  --base-url http://localhost:3000/api \
  --api-key sk-your-openwebui-api-key \
  --model-fast sonatrach-IA-fast \
  --model-reasoning sonatrach-IA-reasoning
```

### 4.3 Direct vLLM Backend Run (Bypassing UI)
To test the raw vLLM server directly on port 8000:
```bash
python benchmark.py \
  --base-url http://localhost:8000/v1 \
  --api-key none \
  --model sonatrach-IA
```

### 4.4 Advanced Command-Line Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--base-url` | `http://localhost:3000/api` | Target endpoint (`/api` for Open WebUI, `/v1` for vLLM). |
| `--api-key` | `none` | API Key generated in Open WebUI. |
| `--model-fast` | `sonatrach-IA-fast` | Model ID configured for the Fast preset. |
| `--model-reasoning` | `sonatrach-IA-reasoning` | Model ID configured for the Reasoning preset. |
| `--model` | `None` | Shortcut to test a single model for both presets. |
| `--concurrencies` | `1 4 16 32 64 128` | Concurrency tiers to test. Custom example: `--concurrencies 1 8 32`. |
| `--multiplier` | `2` | Multiplier for total requests per stage (e.g., 16 users $\times$ 2 = 32 requests). |
| `--presets` | `both` | Which presets to test: `fast`, `reasoning`, or `both`. |
| `--output-dir` | `benchmark_results` | Directory where output files are saved. |

---

## 5. Output Formats & Reports

Every run produces **three levels of output**:

### 5.1 Live Terminal Summary Table
During the run, a structured table updates in the console after every concurrency stage:

```text
+---------------+--------+--------+---------------------+-----------------+--------------------+-------------------+-------------+------------------+---------------+
|   Concurrency |   Reqs |   Fail | TTFT (p50/p95 ms)   |   TPOT (p50 ms) | User tok/s (p50)   |   Cluster Gen tok/s | GPU Avg %   | Peak VRAM (GB)   | Max Temp °C   |
+===============+========+========+=====================+=================+====================+===================+=============+==================+===============+
|             1 |      4 |      0 | 38.2 / 41.5         |           12.4  | 80.6               |              80.6 | 45.2%       | 64.2 GB          | 48.0°C        |
|             4 |      8 |      0 | 45.1 / 62.0         |           13.1  | 76.3               |             302.1 | 78.4%       | 68.5 GB          | 52.0°C        |
|            16 |     32 |      0 | 92.4 / 140.2        |           15.6  | 64.1               |             985.4 | 94.1%       | 74.1 GB          | 57.0°C        |
|            32 |     64 |      0 | 185.0 / 290.4       |           19.2  | 52.0               |            1640.2 | 98.6%       | 82.0 GB          | 61.0°C        |
|            64 |    128 |      0 | 380.2 / 620.1       |           26.4  | 37.8               |            2310.5 | 99.8%       | 96.4 GB          | 66.0°C        |
|           128 |    256 |      0 | 820.5 / 1450.0      |           38.1  | 26.2               |            3120.0 | 100.0%      | 112.5 GB         | 71.0°C        |
+---------------+--------+--------+---------------------+-----------------+--------------------+-------------------+-------------+------------------+---------------+
```

### 5.2 Formatted Markdown Report (`benchmark_results/*.md`)
Auto-saved with a timestamp: `benchmark_results/benchmark_{models}_{timestamp}.md`.
Contains two executive tables per preset:
1. **Latency & Throughput Scaling Table**: Shows success rates, TTFT percentiles (p50, p80, p95), TPOT, mean latency, and overall tok/sec.
2. **Hardware Resource & Thermal Table**: Shows average GPU utilization, peak VRAM per GPU, core temperatures, and total token throughput.

### 5.3 Raw JSON Data (`benchmark_results/*.json`)
Auto-saved with full metadata:
```json
{
  "target_models": {
    "fast": "sonatrach-IA-fast",
    "reasoning": "sonatrach-IA-reasoning"
  },
  "timestamp": "20260910_111000",
  "concurrencies_tested": [1, 4, 16, 32, 64, 128],
  "results": {
    "fast": [
      {
        "concurrency": 1,
        "requests_total": 4,
        "requests_successful": 4,
        "overall_gen_tok_per_sec": 80.6,
        "metrics": {
          "ttft_ms": {"p50": 38.2, "p80": 40.1, "p95": 41.5},
          "tpot_ms": {"p50": 12.4},
          "tok_per_sec": {"p50": 80.6}
        },
        "gpu_metrics": {
          "GPU_0": {"peak_vram_used_gb": 64.2, "avg_utilization_pct": 45.2, "max_temp_c": 48.0}
        }
      }
    ]
  }
}
```
