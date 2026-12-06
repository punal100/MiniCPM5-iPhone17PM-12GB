# MiniCPM5-iPhone17PM-12GB — Looped MiniCPM5-15B-A2.5B on Apple A19 Pro (iPhone 17 Pro Max)

Production deployment guide, SwiftUI app companion, and empirically verified **Apple A19 Pro Metal 4** benchmarks for running **OpenBMB `MiniCPM5-15B-A2.5B`** (15B total / 2.5B active MoE) with our **Mandatory Looped Transformer (`L12..17`, `T=2`, 34 effective layers)**, **Lossless Set 1 BF16→F16 Coda Overlay (`+16 MiB`)**, **opt-in `think_budget=700`**, and **LCO NVMe Flash Slot-Bank Streaming** directly on a **12 GB iPhone 17 Pro Max (`iPhone18,2`, `11.42 GiB` usable RAM)**.

> Companion iOS app source code & `project.yml`: [punal100/MiniCPM5-iOS-App](https://github.com/punal100/MiniCPM5-iOS-App)  
> Authoritative Jetson Orin Nano Super engine patches & benchmarks: [punal100/MiniCPM5-Jetson-Orin-Looped-512K](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K)  
> Pre-trained Binary Adapters & Overlays (`.loopbin`, `.f16ovl`): [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)

## Verified A19 Pro Metal 4 Benchmark Results (`MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf`)

Measured directly on physical **iPhone 17 Pro Max (12 GB, A19 Pro GPU, `MTLGPUFamilyApple10`, `MTLGPUFamilyMetal4`, `has_bfloat=true`, `has_tensor=true`)** running our custom-compiled `llama.xcframework` (`ios-arm64`, `armv8.6-a+dotprod+i8mm+fp16`, Metal shaders embedded, `com.apple.developer.kernel.increased-memory-limit=true`):

| Configuration | Cold/Warm Load | Avg Prefill | Avg Decode | Peak Decode | Peak Footprint (`phys_footprint`) | Min Free Headroom | Thermal State | Verification (`arith`/`math`/`code`/`abstain`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Non-Looped Baseline (`slot-bank=160`) | `1.06 s` | `11.63 tok/s` | `6.74 tok/s` | `7.04 tok/s` | `4,811 MiB` | `1,333 MiB` | `nominal` | **4/4 PASS** (`391`, `60`, `is_balanced`, abstained) |
| Looped + Set 1 BF16 + `tb=700` (`slot-bank=160`) | `7.99 s`* | `10.84 tok/s` | `5.80 tok/s` | `6.12 tok/s` | `4,861 MiB` | `1,283 MiB` | `nominal` | **4/4 PASS** (`391`, `60`, `is_balanced`, abstained) |
| **Looped + Set 1 BF16 + `tb=700` (`slot-bank=256`, Recommended)** | **`1.16 s`** | `11.07 tok/s` | **`7.18 tok/s`** | **`7.72 tok/s`** | **`5,634 MiB`** | **`510 MiB`** | **`nominal`** | **4/4 PASS** (`391`, `60`, `is_balanced`, abstained) |
| Naive `--mmap` (`slot-bank=0`) | `2.87 s` | ❌ Metal OOM | ❌ Metal OOM | — | `kIOGPUCommandBufferCallbackErrorOutOfMemory` | — | `nominal` | Proves LCO slot-bank is mandatory even on 12 GB iOS |

*\*`7.99 s` includes one-time Metal pipeline shader compilation; subsequent launches load in `1.06–1.16 s`.*

## Verified Full-42 & Quick-16 Gatekeeper Results on Physical iPhone 17 Pro Max (`slot-bank=256`)

Running the exact same zero-mutation stack (`MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf` + `jetson_sb_gen2` Looped adapter + Set 1 BF16→F16 coda overlay + opt-in `think_budget=700`, `--slot-bank 256 --decode-window 80`) directly on physical **iPhone 17 Pro Max (`iPhone18,2`, Apple A19 Pro Metal 4)** and graded identically with [`eval_suite.py`](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K/blob/main/benchmarks/eval_suite.py):

| Suite | Overall | Math | Code | Hallucination | Repeat Curse | Avg Prefill | Avg Decode (Peak) | Cycle % | Mean `rep8` | Peak Footprint / Min Free | Thermal State | JSON Artifact |
|---|:---:|:---:|:---:|:---:|:---:|---:|---:|:---:|:---:|---|---|---|
| **Quick-16 (Hard Subset)** | **`16/16` (100.0%)** | **`4/4`** | **`4/4`** | **`4/4`** (`0` hallu) | **`4/4`** | `17.59 tok/s` | **`8.02 tok/s`** (`10.13`) | **`0.0%`** | `0.018` | `5,671 MiB` / `474 MiB` | **`nominal`** | [`ios_bench_quick16_sb256_graded.json`](./benchmarks/ios_bench_quick16_sb256_graded.json) |
| **True Full-42 Gatekeeper** | **`41/42` (97.62%)** | **`12/12`** | **`9/10`** | **`12/12`** (`0` hallu) | **`8/8`** | `16.86 tok/s` | **`7.86 tok/s`** (**`10.64`**) | **`0.0%`** | `0.023` | `5,695 MiB` / `449 MiB` | **`fair`** (`nominal`→`fair`) | [`ios_bench_full42_sb256_graded.json`](./benchmarks/ios_bench_full42_sb256_graded.json) |

*Only single failure across all 42 tasks: `code_05` (`AttributeError`), while passing `math_10` (`24`) at `10.64 tok/s`, all 12/12 Math, all 12/12 Hallucination (`0` hallucinations), and all 8/8 Repeat Curse with `0.0%` cycles!*

## Key Architectural Findings
1. **LCO Flash Slot-Bank Streaming Is Mandatory Even on 12 GB iOS:** Even with `com.apple.developer.kernel.increased-memory-limit` enabled on a `11.42 GiB` usable RAM iPhone 17 Pro Max, iOS enforces a `~6,144 MiB` (`6.0 GiB`) per-app Metal/Jetsam footprint cap, causing naive `--mmap` of the `8.56 GB` Q4_K_M GGUF to fail immediately with `kIOGPUCommandBufferCallbackErrorOutOfMemory`.
2. **Looped `slot-bank=256` Beats Non-Looped `slot-bank=160` in Both Accuracy and Speed:** Expanding the LCO expert cache from `160` to `256` slots (`+773 MiB`, staying `449–510 MiB` safely below Jetsam) cuts NAND flash misses enough to lift Looped (`34L` effective depth) decode throughput to **`7.86–8.02 tok/s` avg** (peaking at **`10.64 tok/s`** on `math_10`!), outpacing non-looped `slot-bank=160` (`6.74 tok/s`) while staying thermally `nominal`–`fair` with zero crashes over 42 full tasks.
3. **Zero-Copy NVMe Flash Streaming Telemetry:** Under LCO `use_direct_io=true`, the iPhone 17 Pro Max sustained **`1,483–1,786 MiB/s`** flash streaming bandwidth with **`zerocopy=100%`** and **`91–97%`** expert slot-bank hit rate across 33 effective routed MoE layers.
4. **Cross-Architecture Generalization:** Without a single iOS-specific training step, the Jetson-trained `jetson_sb_gen2` `.loopbin` + Set 1 F16 overlay matched Jetson's **`41/42 (97.62%)`**, **`0.0%` cycle** record directly on Apple A19 Pro Metal 4.

## Recommended Settings
- Model: `MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf` (official OpenBMB LCO checkpoint)
- Loop Adapter: winning `.loopbin` (`L12..17`, `T=2`)
- Precision Overlay: `ovl_set1_shexp20_27_bf16.f16ovl` (`+16 MiB`, lossless BF16→F16 coda)
- Launch arguments (`MiniCPM5Looped.app`): `--slot-bank 256 --decode-window 80 --think-budget 700`
