#!/usr/bin/env python3
"""
Sonatrach Enterprise LLM Benchmarking Suite (Admin-Panel Preset Compliant)
Tests model presets configured in the Open WebUI Admin Panel across concurrencies (1, 4, 16, 32, 64, 128).
Measures: TTFT, TPOT, tok/s, percentiles (p50, p80, p95, p99), GPU/VRAM utilization, and temperature.

NOTE: This script does NOT override 'max_tokens', 'temperature', or 'system_prompt'.
It sends clean user queries to the specific model preset names you configured in the Admin Panel,
ensuring all server-side settings (temperatures, token limits, system prompts) are 100% respected.
"""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

try:
    import httpx
except ImportError:
    print("[ERROR] 'httpx' is required. Install it using: pip install httpx tabulate")
    sys.exit(1)

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False


# ==============================================================================
# 1. HARDWARE MONITOR (GPU / VRAM / TEMPERATURE)
# ==============================================================================

class GPUMonitor:
    """Monitors GPU metrics using nvidia-smi in a background thread."""

    def __init__(self, interval_seconds: float = 0.4):
        self.interval = interval_seconds
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.samples: List[Dict[int, Dict[str, float]]] = []
        self._check_nvidia_smi()

    def _check_nvidia_smi(self):
        self.has_nvidia_smi = shutil.which("nvidia-smi") is not None
        if not self.has_nvidia_smi:
            print("[WARN] 'nvidia-smi' not detected in PATH. GPU metrics will be unavailable.")

    def start(self):
        if not self.has_nvidia_smi:
            return
        self.samples.clear()
        self.running = True
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()

    def stop(self) -> Dict[str, Any]:
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        return self._compute_summary()

    def _monitor_loop(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits"
        ]
        while self.running:
            try:
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
                sample = {}
                for line in res.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 5:
                        gpu_id = int(parts[0])
                        sample[gpu_id] = {
                            "utilization_gpu": float(parts[1]),
                            "memory_used_mb": float(parts[2]),
                            "memory_total_mb": float(parts[3]),
                            "temperature_c": float(parts[4])
                        }
                if sample:
                    self.samples.append(sample)
            except Exception:
                pass
            time.sleep(self.interval)

    def _compute_summary(self) -> Dict[str, Any]:
        if not self.samples:
            return {}

        summary: Dict[str, Any] = {}
        gpu_ids = self.samples[0].keys()

        for gid in gpu_ids:
            utils = [s[gid]["utilization_gpu"] for s in self.samples if gid in s]
            vrams = [s[gid]["memory_used_mb"] for s in self.samples if gid in s]
            totals = [s[gid]["memory_total_mb"] for s in self.samples if gid in s]
            temps = [s[gid]["temperature_c"] for s in self.samples if gid in s]

            summary[f"GPU_{gid}"] = {
                "avg_utilization_pct": round(sum(utils) / len(utils), 1) if utils else 0.0,
                "max_utilization_pct": max(utils) if utils else 0.0,
                "avg_vram_used_gb": round(sum(vrams) / len(vrams) / 1024, 2) if vrams else 0.0,
                "peak_vram_used_gb": round(max(vrams) / 1024, 2) if vrams else 0.0,
                "total_vram_gb": round(totals[0] / 1024, 2) if totals else 0.0,
                "avg_temp_c": round(sum(temps) / len(temps), 1) if temps else 0.0,
                "max_temp_c": max(temps) if temps else 0.0,
            }
        return summary


# ==============================================================================
# 2. TEST QUERIES (PURE USER PROMPTS - NO HARDCODED MAX_TOKENS OR TEMPS)
# ==============================================================================

DEFAULT_TEST_QUERIES = {
    "fast": (
        "Explain the primary differences between light crude oil (Saharan Blend) and heavy crude oil "
        "in terms of API gravity, sulfur content, and refining yields. Provide a concise summary table."
    ),
    "reasoning": (
        "We are planning a 180 km crude oil pipeline transport from Hassi Messaoud to Skikda. "
        "Given an ambient winter temperature of 8°C, an oil viscosity of 35 cSt at 20°C, and an elevation drop of 420m, "
        "1. Formulate the hydraulic head loss and pressure drop equations.\n"
        "2. Determine whether midpoint heating or pressure booster stations are needed.\n"
        "3. Assess risks related to wax deposition and provide a risk mitigation plan."
    )
}


# ==============================================================================
# 3. STATISTICAL UTILITIES
# ==============================================================================

def calculate_percentile(data: List[float], p: float) -> float:
    """Calculates percentile without external dependencies."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = (len(sorted_data) - 1) * (p / 100.0)
    lower = int(idx)
    upper = lower + 1
    if upper >= len(sorted_data):
        return round(sorted_data[lower], 2)
    weight = idx - lower
    return round(sorted_data[lower] * (1.0 - weight) + sorted_data[upper] * weight, 2)


def compute_metrics(latencies: List[float], ttfts: List[float], tpots: List[float], gen_tok_rates: List[float]) -> Dict[str, Any]:
    def stats(arr: List[float]):
        if not arr:
            return {"mean": 0.0, "p50": 0.0, "p80": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
        return {
            "mean": round(sum(arr) / len(arr), 2),
            "p50": calculate_percentile(arr, 50),
            "p80": calculate_percentile(arr, 80),
            "p95": calculate_percentile(arr, 95),
            "p99": calculate_percentile(arr, 99),
            "min": round(min(arr), 2),
            "max": round(max(arr), 2),
        }

    return {
        "ttft_ms": stats([t * 1000 for t in ttfts]),
        "total_latency_s": stats(latencies),
        "tpot_ms": stats([tp * 1000 for tp in tpots]),
        "tok_per_sec": stats(gen_tok_rates)
    }


# ==============================================================================
# 4. BENCHMARK RUNNER
# ==============================================================================

class BenchmarkRunner:
    def __init__(self, base_url: str, api_key: str, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    async def _send_single_request(
        self, client: httpx.AsyncClient, model_id: str, user_prompt: str
    ) -> Dict[str, Any]:
        """
        Sends request WITHOUT max_tokens or temperature.
        The server/admin panel configuration controls all generation parameters.
        """
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        # Notice: NO max_tokens, NO temperature, NO system_prompt!
        # Open WebUI applies the preset associated with model_id.
        payload = {
            "model": model_id,
            "messages": [
                {"role": "user", "content": user_prompt}
            ],
            "stream": True,
            "stream_options": {"include_usage": True}
        }

        t_start = time.perf_counter()
        t_first_token: Optional[float] = None
        output_tokens = 0
        prompt_tokens = 0
        success = False
        error_msg = ""

        try:
            async with client.stream("POST", url, headers=headers, json=payload, timeout=self.timeout) as resp:
                if resp.status_code != 200:
                    err_body = await resp.aread()
                    return {"success": False, "error": f"HTTP {resp.status_code}: {err_body.decode(errors='ignore')[:200]}"}

                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            if t_first_token is None:
                                t_first_token = time.perf_counter()
                            
                            choices = chunk.get("choices", [])
                            if choices and len(choices) > 0:
                                delta = choices[0].get("delta", {})
                                if delta.get("content") or delta.get("reasoning_content"):
                                    output_tokens += 1

                            if "usage" in chunk and chunk["usage"]:
                                usage = chunk["usage"]
                                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                                output_tokens = usage.get("completion_tokens", output_tokens)
                        except Exception:
                            continue

                t_end = time.perf_counter()
                success = True

        except Exception as e:
            t_end = time.perf_counter()
            error_msg = str(e)

        e2e_latency = t_end - t_start
        ttft = (t_first_token - t_start) if t_first_token else e2e_latency
        gen_duration = max(e2e_latency - ttft, 0.001)
        tpot = gen_duration / max(output_tokens - 1, 1)
        tok_per_sec = output_tokens / gen_duration if output_tokens > 0 else 0.0

        return {
            "success": success,
            "error": error_msg,
            "latency": e2e_latency,
            "ttft": ttft,
            "tpot": tpot,
            "output_tokens": output_tokens,
            "prompt_tokens": prompt_tokens,
            "tok_per_sec": tok_per_sec
        }

    async def run_concurrency_stage(
        self, concurrency: int, num_requests: int, model_id: str, prompt: str
    ) -> Dict[str, Any]:
        """Executes a load test at a specific concurrency level."""
        print(f"\n---> Model: [{model_id}] | Concurrency: {concurrency} users | Total Requests: {num_requests} ...")

        monitor = GPUMonitor(interval_seconds=0.4)
        monitor.start()

        sem = asyncio.Semaphore(concurrency)
        limits = httpx.Limits(max_connections=concurrency + 20, max_keepalive_connections=concurrency + 10)

        async def worker(client: httpx.AsyncClient):
            async with sem:
                return await self._send_single_request(client, model_id, prompt)

        stage_start = time.perf_counter()
        async with httpx.AsyncClient(limits=limits) as client:
            tasks = [worker(client) for _ in range(num_requests)]
            results = await asyncio.gather(*tasks)
        stage_end = time.perf_counter()

        gpu_stats = monitor.stop()
        total_duration = stage_end - stage_start

        successful = [r for r in results if r["success"]]
        failed = [r for r in results if not r["success"]]

        latencies = [r["latency"] for r in successful]
        ttfts = [r["ttft"] for r in successful]
        tpots = [r["tpot"] for r in successful]
        tok_rates = [r["tok_per_sec"] for r in successful]
        total_gen_tokens = sum(r["output_tokens"] for r in successful)
        total_prompt_tokens = sum(r["prompt_tokens"] for r in successful)

        overall_throughput = total_gen_tokens / total_duration if total_duration > 0 else 0.0
        metrics = compute_metrics(latencies, ttfts, tpots, tok_rates)

        return {
            "concurrency": concurrency,
            "requests_total": num_requests,
            "requests_successful": len(successful),
            "requests_failed": len(failed),
            "duration_seconds": round(total_duration, 2),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_gen_tokens,
            "overall_gen_tok_per_sec": round(overall_throughput, 2),
            "metrics": metrics,
            "gpu_metrics": gpu_stats,
            "errors": [f["error"] for f in failed[:5]]
        }


# ==============================================================================
# 5. TERMINAL AND MARKDOWN FORMATTERS
# ==============================================================================

def format_terminal_table(stage_results: List[Dict[str, Any]]):
    headers = [
        "Concurrency", "Reqs", "Fail", "TTFT (p50/p95 ms)", "TPOT (p50 ms)", 
        "User tok/s (p50)", "Cluster Gen tok/s", "GPU Avg %", "Peak VRAM (GB)", "Max Temp °C"
    ]
    rows = []
    for s in stage_results:
        m = s["metrics"]
        ttft_str = f"{m['ttft_ms']['p50']} / {m['ttft_ms']['p95']}"
        tpot_str = f"{m['tpot_ms']['p50']}"
        tok_str = f"{m['tok_per_sec']['p50']}"
        cluster_tok = f"{s['overall_gen_tok_per_sec']}"

        gpus = s.get("gpu_metrics", {})
        if gpus:
            avg_util = round(sum(v["avg_utilization_pct"] for v in gpus.values()) / len(gpus), 1)
            max_vram = max(v["peak_vram_used_gb"] for v in gpus.values())
            max_temp = max(v["max_temp_c"] for v in gpus.values())
            gpu_str = f"{avg_util}%"
            vram_str = f"{max_vram} GB"
            temp_str = f"{max_temp}°C"
        else:
            gpu_str, vram_str, temp_str = "N/A", "N/A", "N/A"

        rows.append([
            s["concurrency"], s["requests_total"], s["requests_failed"],
            ttft_str, tpot_str, tok_str, cluster_tok, gpu_str, vram_str, temp_str
        ])

    if HAS_TABULATE:
        print("\n" + tabulate(rows, headers=headers, tablefmt="grid"))
    else:
        print("\n" + " | ".join(headers))
        for r in rows:
            print(" | ".join(str(c) for c in r))


def generate_markdown_report(
    target_models: Dict[str, str], timestamp_str: str, all_results: Dict[str, List[Dict[str, Any]]], output_filepath: str
):
    md = []
    md.append(f"# Benchmark Report: Admin Panel Presets")
    md.append(f"**Execution Timestamp:** `{timestamp_str}`  ")
    md.append(f"**Tested Models:** `{target_models}`  \n")
    md.append("Generation parameters (temperature, max tokens, system prompt) were controlled entirely by the Open WebUI Admin Panel.\n")

    for preset_label, stages in all_results.items():
        model_id = target_models[preset_label]
        md.append(f"## Preset: {preset_label.upper()} (Model ID: `{model_id}`)")
        md.append("")

        # Table 1: Latency & Throughput Metrics
        md.append("### 1. Latency & Throughput Scaling")
        md.append("| Concurrency | Success Rate | TTFT p50 (ms) | TTFT p80 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | Mean Latency (s) | Cluster Throughput (tok/s) |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for s in stages:
            m = s["metrics"]
            succ_rate = f"{(s['requests_successful'] / max(s['requests_total'], 1)) * 100:.1f}%"
            md.append(
                f"| **{s['concurrency']}** | {succ_rate} ({s['requests_successful']}/{s['requests_total']}) | "
                f"{m['ttft_ms']['p50']} | {m['ttft_ms']['p80']} | {m['ttft_ms']['p95']} | "
                f"{m['tpot_ms']['p50']} | {m['total_latency_s']['mean']}s | **{s['overall_gen_tok_per_sec']}** |"
            )
        md.append("")

        # Table 2: Hardware & Thermal Metrics
        md.append("### 2. Hardware Resource & Thermal Behavior")
        md.append("| Concurrency | Target GPUs | Avg GPU Util (%) | Peak VRAM / GPU (GB) | Avg Temp (°C) | Max Temp (°C) | Total Tokens |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for s in stages:
            gpus = s.get("gpu_metrics", {})
            if gpus:
                target_gpus = ", ".join(gpus.keys())
                avg_util = f"{sum(v['avg_utilization_pct'] for v in gpus.values()) / len(gpus):.1f}%"
                peak_vram = f"{max(v['peak_vram_used_gb'] for v in gpus.values())} / {list(gpus.values())[0]['total_vram_gb']} GB"
                avg_temp = f"{sum(v['avg_temp_c'] for v in gpus.values()) / len(gpus):.1f}°C"
                max_temp = f"{max(v['max_temp_c'] for v in gpus.values())}°C"
            else:
                target_gpus, avg_util, peak_vram, avg_temp, max_temp = "N/A", "N/A", "N/A", "N/A", "N/A"

            total_toks = s["total_prompt_tokens"] + s["total_completion_tokens"]
            md.append(
                f"| **{s['concurrency']}** | {target_gpus} | {avg_util} | {peak_vram} | {avg_temp} | {max_temp} | {total_toks:,} |"
            )
        md.append("\n---\n")

    with open(output_filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\n[+] Markdown Report written to: {output_filepath}")


# ==============================================================================
# 6. MAIN CLI ENTRYPOINT
# ==============================================================================

async def main():
    parser = argparse.ArgumentParser(description="Sonatrach LLM Concurrency & Hardware Benchmark (Admin Presets)")
    parser.add_argument(
        "--base-url", type=str, default="http://localhost:3000/api",
        help="Endpoint URL. Use http://localhost:3000/api for Open WebUI, or http://localhost:8000/v1 for vLLM."
    )
    parser.add_argument(
        "--api-key", type=str, default="none",
        help="API Key (For Open WebUI: get it from Settings -> Account -> API Keys; For vLLM: 'none')"
    )
    parser.add_argument(
        "--model-fast", type=str, default="sonatrach-IA-fast",
        help="Model ID of the Fast preset configured in Open WebUI Admin Panel (default: sonatrach-IA-fast)"
    )
    parser.add_argument(
        "--model-reasoning", type=str, default="sonatrach-IA-reasoning",
        help="Model ID of the Reasoning preset configured in Open WebUI Admin Panel (default: sonatrach-IA-reasoning)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Shortcut to test a single model ID for both presets (e.g. --model sonatrach-IA)"
    )
    parser.add_argument(
        "--concurrencies", type=int, nargs="+", default=[1, 4, 16, 32, 64, 128],
        help="List of concurrency levels to test (default: 1 4 16 32 64 128)"
    )
    parser.add_argument(
        "--multiplier", type=int, default=2,
        help="Multiplier for total requests per concurrency stage (e.g. 2 means 16 users send 32 requests)"
    )
    parser.add_argument(
        "--presets", type=str, nargs="+", choices=["fast", "reasoning", "both"], default=["both"],
        help="Which presets to test: 'fast', 'reasoning', or 'both'"
    )
    parser.add_argument(
        "--output-dir", type=str, default="benchmark_results",
        help="Directory to save reports"
    )
    args = parser.parse_args()

    # Determine model IDs for presets
    fast_model = args.model if args.model else args.model_fast
    reasoning_model = args.model if args.model else args.model_reasoning

    preset_targets = {}
    if "both" in args.presets:
        preset_targets = {"fast": fast_model, "reasoning": reasoning_model}
    else:
        for p in args.presets:
            preset_targets[p] = fast_model if p == "fast" else reasoning_model

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    runner = BenchmarkRunner(base_url=args.base_url, api_key=args.api_key)

    print("=" * 80)
    print(f" SONATRACH LLM BENCHMARK SUITE - ADMIN PANEL PRESET MODE")
    print(f" Endpoint        : {args.base_url}")
    print(f" Fast Model ID   : {fast_model}")
    print(f" Reasoning Model : {reasoning_model}")
    print(f" Concurrencies   : {args.concurrencies}")
    print(f" Parameters Mode : 100% Server/Admin-Panel Managed (no client override)")
    print("=" * 80)

    # Connectivity / Warmup check
    first_preset = list(preset_targets.keys())[0]
    first_model = preset_targets[first_preset]
    print(f"\n[i] Sending 1 warmup request to '{first_model}' to verify connection...")
    warmup_res = await runner._send_single_request(httpx.AsyncClient(), first_model, "Hello")
    if not warmup_res["success"]:
        print(f"[ERROR] Warmup check failed: {warmup_res['error']}")
        print("Please verify:")
        print(f"  1. Is the endpoint '{args.base_url}' reachable?")
        print(f"  2. Does the model ID '{first_model}' exist in your Admin Panel?")
        print(f"  3. If testing Open WebUI, did you supply your API Key (--api-key)?")
        sys.exit(1)
    print(f"[✓] Connection OK ({warmup_res['latency']:.2f}s). Starting benchmark runs.")

    all_results: Dict[str, List[Dict[str, Any]]] = {}

    for preset_key, model_id in preset_targets.items():
        print("\n" + "#" * 80)
        print(f" STARTING BENCHMARK: PRESET [{preset_key.upper()}] -> MODEL [{model_id}]")
        print("#" * 80)

        prompt = DEFAULT_TEST_QUERIES[preset_key]
        stage_results = []

        for c in args.concurrencies:
            num_reqs = max(c * args.multiplier, 4)
            stage_data = await runner.run_concurrency_stage(
                concurrency=c, num_requests=num_reqs, model_id=model_id, prompt=prompt
            )
            stage_results.append(stage_data)
            
            format_terminal_table([stage_data])
            # Cooldown between heavy load bursts
            time.sleep(3.0)

        all_results[preset_key] = stage_results

    # Output file paths
    report_tag = f"{fast_model}_vs_{reasoning_model}".replace("/", "_")
    json_path = os.path.join(args.output_dir, f"benchmark_{report_tag}_{timestamp}.json")
    md_path = os.path.join(args.output_dir, f"benchmark_{report_tag}_{timestamp}.md")

    # Save JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "target_models": preset_targets,
            "timestamp": timestamp,
            "concurrencies_tested": args.concurrencies,
            "results": all_results
        }, f, indent=2)
    print(f"\n[+] Raw JSON Data written to: {json_path}")

    # Save Markdown
    generate_markdown_report(preset_targets, timestamp, all_results, md_path)

    print("\n" + "=" * 80)
    print(" [✓] BENCHMARK COMPLETE FOR ALL PRESETS AND CONCURRENCIES.")
    print(f" Reports saved in: {os.path.abspath(args.output_dir)}")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
