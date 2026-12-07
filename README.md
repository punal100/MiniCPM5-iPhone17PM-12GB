# MiniCPM5-iPhone17PM-12GB — Running 15B Looped MiniCPM5 on iPhone 17 Pro Max (Apple A19 Pro)

Production deployment guide and verified **Apple A19 Pro Metal 4** benchmarks for running **OpenBMB `MiniCPM5-15B-A2.5B`** (15B total / 2.5B active Mixture-of-Experts) with a **34-effective-layer Looped Transformer** (repeating layers 12–17 twice), a **16 MB lossless 16-bit shared-expert overlay**, a **700-token reasoning budget**, and **on-device NVMe flash expert streaming** directly on a **12 GB iPhone 17 Pro Max** (`11.42 GiB` usable RAM, `~6.0 GiB` per-app Metal limit).

> Companion SwiftUI iOS App: [punal100/MiniCPM5-iOS-App](https://github.com/punal100/MiniCPM5-iOS-App)  
> Engine Patches & Jetson Reference Stack: [punal100/MiniCPM5-Jetson-Orin-Looped-512K](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K)  
> Pre-trained Looped Adapters & Overlays (`.loopbin`, `.f16ovl`): [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)

---

## Verified Physical iPhone 17 Pro Max Benchmarks (Apple A19 Pro Metal 4)

All results were measured directly on a physical **iPhone 17 Pro Max (12 GB)** running our custom `llama.xcframework` (`ios-arm64`, Metal 4 with native BF16 & tensor support, increased memory limit entitlement enabled) and graded identically with [`eval_suite.py`](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K/blob/main/benchmarks/eval_suite.py).

| Model & Mode | Benchmark | Score | Breakdown | Avg Prefill | Avg Decode (Peak) | Repetition Cycles | Peak Footprint (Free Headroom) | Thermal State |
|---|---|---:|---|---:|---:|:---:|---|---|
| **4-bit (`Q4_K_M`, 256-slot flash cache — Flagship Recommended)** | **42-Task Suite** | **`41/42` (97.6%)** | **`12/12` Math · `9/10` Code · `12/12` No-Hallucination · `8/8` Anti-Repetition** | `16.9 tok/s` | **`7.86 tok/s`** (`10.64`) | **`0.0%`** | `5,695 MiB` (`449 MiB` free) | `nominal → fair` |
| **4-bit (`Q4_K_M`, 256-slot flash cache — Flagship Recommended)** | **48 Unseen Tasks** | **`37/48` (77.1%)** | **`21/24` Python Assert · `3/4` Stdio (`85.7%` coding)** · `6/10` Math · `4/6` Abstain · `3/4` QA (`+10.4 pp` vs 3-bit) | **`26.4 tok/s`** | **`7.61 tok/s`** (`11.14`) | `8.3%` | `5,705 MiB` (`439 MiB` free) | `serious` |
| **4-bit (`Q4_K_M`, 256-slot flash cache)** | **16-Task Hard Subset** | **`16/16` (100.0%)** | `4/4` Math · `4/4` Code · `4/4` No-Hallucination · `4/4` Anti-Repetition | `17.6 tok/s` | **`8.02 tok/s`** (`10.13`) | **`0.0%`** | `5,671 MiB` (`474 MiB` free) | `nominal` |
| **3-bit (`Q3_gud`, 256-slot flash cache)** | **42-Task Suite** | **`37/42` (88.1%)** | `11/12` Math · `7/10` Code · **`12/12` No-Hallucination** · `7/8` Anti-Repetition | `24.1 tok/s` | **`8.54 tok/s`** (`12.15`) | **`0.0%`** | **`3,808 MiB`** (`2,338 MiB` free) | `fair` |
| **3-bit (`Q3_gud`, 256-slot flash cache)** | **48 Unseen Tasks** | **`32/48` (66.7%)** | `19/24` Python Assert · `2/4` Stdio · `6/10` Math · `5/10` Grounded QA/Abstain | **`40.0 tok/s`** | **`9.97 tok/s`** | — | **`3,822 MiB`** (`2,335 MiB` free) | `serious` |
| *2-bit (`IQ2_M`, speed-only trade-off)* | *42-Task Suite* | *`33/42` (78.6%)* | *`8/12` Math · `7/10` Code · `12/12` No-Hallucination (noticeable accuracy drop vs 4-bit)* | — | *`17.16 tok/s` (`25.77`)* | — | *`219 MiB` dirty (`5,925 MiB` free)* | *`nominal`* |

---

## Flash Cache Sizing & Baseline Comparison (`Q4_K_M`)

| Configuration | Cold/Warm Load | Avg Prefill | Avg Decode (Peak) | Peak Footprint | Min Free Headroom | 4-Prompt Verification |
|---|---:|---:|---:|---:|---:|---|
| Non-looped baseline (160-slot cache) | `1.06 s` | `11.6 tok/s` | `6.74 tok/s` (`7.04`) | `4,811 MiB` | `1,333 MiB` | 4/4 Pass |
| Looped + 16-bit overlay (160-slot cache) | `1.16 s`* | `10.8 tok/s` | `5.80 tok/s` (`6.12`) | `4,861 MiB` | `1,283 MiB` | 4/4 Pass |
| **Looped + 16-bit overlay (256-slot cache — Recommended)** | **`1.16 s`** | `11.1 tok/s` | **`7.18 tok/s`** (`7.72`) | **`5,634 MiB`** | **`510 MiB`** | **4/4 Pass** |
| Naive memory-mapping (no expert cache) | `2.87 s` | Metal OOM | — | Exceeds 6.0 GiB cap | — | Fails immediately on iOS |

*\*First launch takes ~8 s for one-time Metal shader compilation; subsequent launches load in ~1.1 s.*

---

## Key Architectural Findings

1. **Flash Expert Streaming Is Required Even on 12 GB iPhones:** Even with `com.apple.developer.kernel.increased-memory-limit` enabled, iOS caps a single app's Metal footprint at `~6.0 GiB` (`6,144 MiB`), causing naive memory-mapping of the `8.56 GB` 4-bit model to abort with a Metal out-of-memory error. Direct-I/O flash expert streaming sustains **`1,483–1,786 MiB/s`** flash bandwidth with **91–97% cache hit rate** and zero crashes.
2. **256-Slot Looped Mode Beats 160-Slot Non-Looped Mode in Both Speed and Accuracy:** Expanding the expert cache from 160 to 256 slots cuts flash misses enough to run our 34-layer Looped Transformer at **`7.86–8.02 tok/s` average (`10.64 tok/s` peak)**—faster than the 28-layer non-looped baseline (`6.74 tok/s`)—while hitting **`41/42 (97.6%)`** with zero hallucinations and zero repetition cycles.
3. **Zero-Disk 2-Bit Speed Profile:** Using the 2-bit `IQ2_M` checkpoint with standard memory-mapping (no slot bank needed) reaches **`17.16 tok/s` average (`25.77 tok/s` peak)** while consuming just **`219 MiB`** of dirty app memory (`5.9 GiB` free headroom).

## Recommended App Launch Arguments
- **Best Accuracy (4-bit):** `--model-file MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf --slot-bank 256 --decode-window 80 --think-budget 700`
- **Balanced Speed & Headroom (3-bit):** `--model-file MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf --slot-bank 256 --think-budget 700`
- **Maximum Speed (2-bit, ~26 tok/s peak):** `--model-file MiniCPM5-15B-A2.5B-IQ2_M.gguf --mmap --no-overlay --slot-bank 0 --think-budget 700`
