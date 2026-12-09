# MiniCPM5-15B-A2.5B on iPhone 17 Pro Max (12 GB, Apple A19 Pro Metal 4)

[![iOS Companion App](https://img.shields.io/badge/iOS%20App-SwiftUI%20Runner-0A84FF)](https://github.com/punal100/MiniCPM5-iOS-App)
[![Hugging Face Hub (Apache-2.0)](https://img.shields.io/badge/Hugging%20Face-MiniCPM5--Looped--15B--A2.5B%20(Apache--2.0)-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B)
[![Main Core Repo](https://img.shields.io/badge/Main%20Core%20Repo-MiniCPM5--Looped--512K-1D4ED8?logo=github)](https://github.com/punal100/MiniCPM5-Looped-512K)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Verified **Apple A19 Pro Metal 4** benchmarks and deployment configuration for running **OpenBMB `MiniCPM5-15B-A2.5B`** (15B total / 2.5B active Mixture-of-Experts) as a **34-effective-layer Looped Transformer** directly on a **12 GB iPhone 17 Pro Max** (`~6.0 GiB` iOS foreground Metal cap)—using our reversible `5.46 MiB` Looped `v1.1` adapter, a `16 MiB` FP16 shared-expert precision overlay, and direct-I/O flash expert streaming without modifying base `.gguf` weights on disk.

- **SwiftUI iOS App & Build Guide:** [punal100/MiniCPM5-iOS-App](https://github.com/punal100/MiniCPM5-iOS-App)
- **Engine Patches, Full Zero-Overlap Benchmarks & Training Code:** [punal100/MiniCPM5-Looped-512K](https://github.com/punal100/MiniCPM5-Looped-512K)
- **Pre-trained Adapters & Overlays (~24 MB total):** [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) *(100% Apache-2.0)*

---

## 1. Verified Physical iPhone 17 Pro Max Benchmarks (Apple A19 Pro Metal 4)

All results were measured directly on a physical **iPhone 17 Pro Max (12 GB)** running our custom `llama.xcframework` (`ios-arm64`, Metal 4 with native BF16 & tensor ops, `com.apple.developer.kernel.increased-memory-limit` enabled) with greedy decoding (`temperature=0.0`, `700`-token thinking cap).

| Quantization & Configuration | Benchmark Suite | Score | Breakdown | Avg Prefill | Avg Decode (Peak) | Repetition Loops | Peak Footprint (Free) | Thermal |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **4-Bit (`Q4_K_M`, 256-slot) + Looped `v1.1` (`5.46 MiB`) — Recommended** | **42-Task Local Suite** | **`41/42` (97.6%)** | **`12/12` Math · `9/10` Code · `12/12` Abstention · `8/8` Anti-Rep** | `16.9 tok/s` | **`7.94 tok/s`** (`10.49`) | **`0.0%`** | `5,687 MiB` (`458 MiB`) | `nominal → fair` |
| **4-Bit (`Q4_K_M`, 256-slot) + Looped `v1.1` (`5.46 MiB`) — Recommended** | **48 Unseen Code & Math** | **`35/48` (72.9%)** | **`24/28` (`85.7%`) Coding** · `0` timeouts | `25.8 tok/s` | **`7.46 tok/s`** | **`0.0%`** | `5,693 MiB` (`456 MiB`) | `fair` |
| **4-Bit (`Q4_K_M`, 256-slot) + Looped RL-Only** | **48 Unseen Code & Math** | **`39/48` (81.3%)** | **`24/28` (`85.7%`) Coding** · **`8/10` Math** · `4/6` Abstain · `3/4` QA | **`26.4 tok/s`** | **`7.61 tok/s`** (`11.14`) | `2.1%` | `5,688 MiB` (`462 MiB`) | `fair` |
| **4-Bit (`Q4_K_M`, 256-slot) + Looped RL-Only** | **100 Unseen Code & Math** | **`69/100` (69.0%)** | **`43/56` (`76.8%`) Coding** · `15/22` Math · `7/16` Abstain · `4/6` QA | `24.8 tok/s` | **`7.62 tok/s`** | `10.0%` | `5,692 MiB` (`457 MiB`) | `fair` |
| **4-Bit (`Q4_K_M`, 256-slot) + Looped** | **16-Task Hard Subset** | **`16/16` (100.0%)** | `4/4` Math · `4/4` Code · `4/4` Abstention · `4/4` Anti-Rep | `17.6 tok/s` | **`8.02 tok/s`** (`10.13`) | **`0.0%`** | `5,671 MiB` (`474 MiB`) | `nominal` |
| **3-Bit (`Q3_gud`, 256-slot) + Looped** | **42-Task / 48 Unseen** | `37/42` · `32/48` | `11/12` Math · `12/12` Abstention · `21/28` unseen coding | `24.1–40.0` | **`8.54–9.97 tok/s`** (`12.15`) | **`0.0%`** | **`3,808 MiB`** (`2.3 GiB`) | `fair` |
| *2-Bit (`IQ2_M`, zero-disk speed tier)* | *42-Task Local Suite* | *`33/42` (78.6%)* | *`8/12` Math · `7/10` Code · `12/12` Abstention* | — | *`17.16 tok/s` (`25.77`)* | — | *`219 MiB` dirty* | *`nominal`* |

---

## 2. How This 4-Bit Mobile Stack Compares to Full-Precision & Larger Models

Running a 15B-parameter model on a phone means staying under iOS's `6.0 GiB` foreground Metal ceiling—something neither original BF16 (`28.0 GiB`), 8-bit `Q8_0` (`14.9 GiB`), nor newer 2× larger models (`Qwen4-35B-A3B`, `Gemma 4 26B / 31B`, `Qwen3.5/3.6/3.8-27B`) can do natively.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/model_landscape_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/model_landscape_comparison_light.png">
    <img src="assets/model_landscape_comparison_light.png" alt="Model Landscape: Base Capability Density and Weight Footprint Across Open-Weight Tiers" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/blind_vault_rc1_4k_fleet_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/blind_vault_rc1_4k_fleet_light.png">
    <img src="assets/blind_vault_rc1_4k_fleet_light.png" alt="Extended 4K Reasoning Scaling and Cross-Silicon Portability" width="100%">
  </picture>
</p>

| Model / Precision Tier | Total / Active Params | Weight Size *(4-Bit)* | Fits `6 GiB` iOS App Cap? | Highlight Benchmarks |
| :--- | :---: | :---: | :---: | :--- |
| **Ours: `MiniCPM5-15B` 4-Bit Looped `v1.1`** | **`15B` / `2.5B`** MoE | **`8.58 GiB`** (`5.55–5.69 GiB` RSS) | **Yes** (256-slot flash cache) | **`41/42` on iPhone (`0%` loops)**; sweeps stock 4-bit **`11–0–1`** on 12 zero-overlap benchmarks (`2.90×` Olympiads, `-29 pp` SimpleQA hallucinations); wins `4/7` at `4K` cap. |
| `MiniCPM5-15B` Original BF16 / 8-Bit (`Q8_0`) | `15B` / `2.5B` MoE | `28.0 GiB` / `14.9 GiB` | No (BF16) / Slow flash (`Q8_0`) | Official BF16 unconstrained: `97.3%` AIME '25, `95.8%` AIME '26, `82.1%` LCB v6, `64.4` 36-bench avg. |
| `Qwen3.5-9B` / `Gemma 4 12B` *(similar size)* | `9B–12B` Dense | `18–24 GiB` (`5.5–7.5 GiB`) | `9B` tight / `12B` exceeds cap | Official BF16 36-bench avg: `53.7` (`Qwen3.5-9B`), `51.9` (`Gemma 4 12B`). |
| `Gemma 4 26B-A4B` / `Qwen3.5–3.6 35B-A3B` | `26B–35B` / `3–3.8B` MoE | `48–70 GiB` (`15–20 GiB`) | No (`16–24+ GB` RAM) | Official BF16 36-bench avg: `55.1` (`Gemma 4 26B`), `58.7–59.9` (`Qwen3.5/3.6 35B`). |
| `Qwen4-35B-A3B` *(Dec 2026)* | `35B` / `3B` MoE *(+20B n-gram)* | `105.8 GiB` *(split `16–20 GiB`)* | No (`24+ GB` RAM) | Official BF16: `86.9` GPQA, `61.8` DeepSWE v1.1, `51.7` NL2Repo. |
| `Qwen3.5/3.6/3.8-27B` / `Gemma 4 31B` / `Gemma 3 27B` | `27B–31B` Dense | `54–58 GiB` (`16–18 GiB`) | No (`24+ GB` RAM) | Official BF16: `63.0–63.2` avg (`Qwen3.5/3.6-27B`); `89.2` GPQA & `90.3` LCB v6 (`Qwen3.8-27B`); `89.2` AIME '26 (`Gemma 4 31B`). |

*See the [main core repository](https://github.com/punal100/MiniCPM5-Looped-512K) for the complete 12-benchmark zero-overlap tables (`700`-token & `4K` thinking budgets) and full source citations.*

---

## 3. Flash Cache Sizing & Baseline Comparison (`Q4_K_M`)

| Configuration | Cold/Warm Load | Avg Prefill | Avg Decode (Peak) | Peak Footprint | Min Free Headroom | 4-Prompt Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Non-looped baseline (160-slot cache) | `1.06 s` | `11.6 tok/s` | `6.74 tok/s` (`7.04`) | `4,811 MiB` | `1,333 MiB` | `4/4` Pass |
| Looped + FP16 overlay (160-slot cache) | `1.16 s`* | `10.8 tok/s` | `5.80 tok/s` (`6.12`) | `4,861 MiB` | `1,283 MiB` | `4/4` Pass |
| **Looped + FP16 overlay (256-slot cache — Recommended)** | **`1.16 s`** | `11.1 tok/s` | **`7.94 tok/s`** (`10.49`) | **`5,634–5,687 MiB`** | **`458–510 MiB`** | **`4/4` Pass** |
| Naive memory-mapping (no expert cache) | `2.87 s` | Metal OOM | — | Exceeds `6.0 GiB` cap | — | Fails on iOS |

*\*First launch takes ~8 s for one-time Metal shader compilation; subsequent launches load in ~1.1 s.*

### Key Mobile Findings
1. **Flash Expert Streaming Beats Naive `mmap` on iOS:** Even with the increased-memory-limit entitlement, iOS enforces a `~6.0 GiB` (`6,144 MiB`) Metal working-set limit. Direct-I/O flash streaming sustains **`1,483–1,786 MiB/s`** with **91–97% cache hit rate** and zero OOM kills.
2. **256-Slot Looped 34L Beats 160-Slot Non-Looped 28L in Both Speed and Quality:** Expanding the flash slot bank from 160 to 256 cuts storage misses enough to run 34 effective layers at **`7.94 tok/s` average (`10.64 tok/s` peak)** while hitting **`41/42 (97.6%, 0% loops)`**.
3. **Zero-Disk 2-Bit Tier:** `IQ2_M` with standard memory-mapping reaches **`17.16 tok/s` average (`25.77 tok/s` peak)** at just `219 MiB` dirty memory.

## Recommended App Launch Arguments
- **Recommended 4-Bit (`v1.1`):** `--model-file MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf --slot-bank 256 --decode-window 80 --think-budget 700`
- **Balanced 3-Bit:** `--model-file MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf --slot-bank 256 --think-budget 700`
- **Maximum Speed 2-Bit (~26 tok/s peak):** `--model-file MiniCPM5-15B-A2.5B-IQ2_M.gguf --mmap --no-overlay --slot-bank 0 --think-budget 700`

---

## Licenses & Attribution

- **Repository, Commercial-Safe Adapters (minicpm5_loop_a2_c1_s0240.loopbin, spsa_v1.loopbin), & FP16 Overlay (ovl_set1_shexp20_27_bf16.f16ovl):** [Apache License 2.0](LICENSE) — available on the main hardware-agnostic hub [**punalmanalan/MiniCPM5-Looped-15B-A2.5B**](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) and core repo [**punal100/MiniCPM5-Looped-512K**](https://github.com/punal100/MiniCPM5-Looped-512K).
- **Base Model:** [OpenBMB MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0).
- **Legacy Stage 3 Research Preview (1.1, CC-BY-NC-4.0 — Non-Commercial Research Only):** Benchmarks citing 1.1 (minicpm5_loop_rc1_opsd_r16_s400.loopbin), jetson_stageb_v1, or 
lvr_v1 refer to non-commercial research-only checkpoints archived at [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters). For commercial deployments, use the 100% Apache-2.0 Stage 4 stack from [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B).
