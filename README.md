---
license: apache-2.0
base_model: TelegramMessenger/TinyASR
pipeline_tag: automatic-speech-recognition
language:
- en
- es
- it
- pt
tags:
- tinyasr
- zipformer
- asr
- automatic-speech-recognition
- speech-recognition
- multilingual
- ternary
- spqt
- base-243
- phoenix-2
- quantized
- zero-float
- no-std
- rust
- quanttern
- vad
- on-device
---


# 🔬⚖️ tinyasr-spqt-pq — Mechanistic & Simplex Auditing Fork

> **Status: 🚧 Staged Research Fork (`v0.1.0-staging`)**  
> **Upstream Base:** [`8b-is/tinyasr-spqt-pq`](https://github.com) · **Companion Audit Lab:** [`Borealiscodes/santa-mech-interp`](https://github.com) *(bridging repository & experimental PDF write-up currently being staged)*

---

### 📋 Staging Note
This fork is actively being staged given it is 5am and I am sleepy 😴. To connect `8b-is`'s zero-float (`FP_OPS = 0`), Base-243 ternary compression runtime with the white-box mechanistic interpretability and falsification gates from `santa-mech-interp`. The standalone companion repository referenced in the experimental PDF is queued for creation—see below for the planned integration architecture.

---

### 🎯 Research Objective
This fork extends `8b-is`'s zero-float (`FP_OPS = 0`), Base-243 ternary compression stack (`SPQT` / `2P-Phoenix-2`, `PQTA01`) with white-box mechanistic interpretability probes to test a core edge-AI hypothesis:

> **Does Hessian-compensated ternary quantization with exact $p/q$ rational scaling preserve internal decision geometry and prevent the positional slot collapse (`Slot-B` bias) and activation drift observed in standard dynamic `INT8` quantization?**

### 🧪 Planned Auditing & CI Falsification Gates
Building on `8b-is`'s deterministic `CRC32` and exhaustive `0..=242` Base-243 verification, this fork stages automated pass/fail circuit gates:

- **Gate M1 — Representation & Circuit Fidelity:** Measures layer-wise cosine similarity, terminal exit-twist drift ($\Delta\theta$), and mid-pass activation patching recovery against the `FP32` baseline.
- **Gate M2 — Simplex Invariance (`Aitchison clr`):** Evaluates centered log-ratio (`clr`) output margins across permuted candidate/token slots to verify that `2P-Phoenix-2` (`3.20 bpw`) avoids `INT8`-style rounding collapse.
- **Gate M3 — Fused Kernel Edge Latency:** Benchmarks native zero-float integer/ternary `matvec` execution against strict real-time edge CPU ceilings.

### 📜 Upstream Attribution
All core `#![no_std]` Rust crates (`tinyasr-pq-augment`), `PQ-VAD`, `QuantTern` prosody routines, and `PQTA01` compression tools originate from **[`8b-is/tinyasr-spqt-pq`](https://github.com)** (Apache-2.0), derived from **[`TelegramMessenger/TinyASR`](https://github.com)** (Apache-2.0). Mechanistic auditing methodology is adapted from **[`Borealiscodes/santa-mech-interp`](https://github.com)** (MIT).

---

# `eightb/tinyasr-spqt-pq` — TinyASR-SPQT-PQ (`en-es-it-pt`)

**Source Code:** [git.8s.is/8b-is/tinyasr-spqt-pq](https://git.8s.is/8b-is/tinyasr-spqt-pq) (canonical) · [github.com/8b-is/tinyasr-spqt-pq](https://github.com/8b-is/tinyasr-spqt-pq) (mirror) · **Weights & Model Card:** [huggingface.co/eightb/tinyasr-spqt-pq](https://huggingface.co/eightb/tinyasr-spqt-pq)

> **What `PQ` means here:** **`PQ` = `p/q` — exact whole-number fractions** (like `1/3` instead of floating-point `0.3333333333333333`), **not** post-quantum cryptography. Everything in `tinyasr-pq-augment` runs with zero floating-point instructions (`FP_OPS = 0`).

**`TinyASR-SPQT-PQ`** builds on [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) ([`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr), Apache-2.0) — augmenting it with **8b-is**'s zero-float (`FP_OPS = 0`) Rust runtime stack and **Base-243 SPQT / Phoenix-2** ternary weight compression. On pure 47-second post-training quantization (no retraining), our flagship `33.27 MB` `.pqta.gz` **virtually ties Telegram's full-dataset QAT INT4 on Italian and Spanish** when re-run by a teammate on a separate PC across `2,309` unseen clips, while trailing modestly on English and Portuguese (both the small split and expanded full-dataset results are reported below).

1. **SPQT Base-243 & 2-Plane `Phoenix-2` Weight Containers (`PQTA01`)** — Packs balanced ternary weights `{-1, 0, +1}` at `5 trits/byte` (`0..=242`, `1.60 bpw` per plane / `3.20 bpw` for 2-plane residual `Phoenix-2`) with Q24 integer scales (`1.0 = 2^24`), per-tensor IEEE-802.3 CRC32 verification, and pure-integer IEEE-754 bit decoding (`FP_OPS = 0`).
2. **Zero-Float `PQ-VAD` Pre-Gate (`baye-ear-core` + `NoiseDetector` + `MarineSalience`)** — `#![no_std]`, `#![forbid(unsafe_code)]`, `#![deny(clippy::float_arithmetic)]` streaming 16 kHz acoustic gate (`EarAnalyzer` state `< 256 B` vs `2.20 MB` Silero ONNX) running **`2.13×` faster** than Silero VAD (`4,152×` realtime), skipping **`66.97%`** of Silero chunks on sparse speech streams with **no accuracy loss**.
3. **`QuantTern` (`qt:xx`) Acoustic Prosody & Emotion Channel** — Emits exact reduced `p/q` Valence-Arousal-Dominance ternary emotion tags (`qt:xx`), AMDF pitch (`75..=320 Hz`), spectral centroid, `Q12` warmth, and `Q15` RMS alongside every transcribed utterance and word timestamp — in `~3 ms` per `5.86 s` clip (`~1,946×` realtime) with zero floating-point operations.

> **Upstream Attribution (Apache-2.0):** All model weights in this repository are post-training quantized derivatives of **`TelegramMessenger/TinyASR`** (`checkpoints/float32/en-es-it-pt/model.safetensors` & `eou_head.dequantized.safetensors`, created by `dkaraush` / Telegram Messenger, Apache-2.0, trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) CC BY 3.0). Voice activity comparison uses [Silero VAD](https://github.com/snakers4/silero-vad) (MIT). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

---

## Measured Speech Benchmarks (All 4 Languages, End-to-End Rust Verification)

Every `.pqta` file below was verified directly through Rust `tinyasr-pq-bench verify-pqta` (header/body/per-tensor CRC32 + exhaustive `0..=242` Base-243 validation) and decoded end-to-end through `tinyasr-pq-bench pqta-eval` (`beam=4`, `threads=8`, zero-float Q24→IEEE-754 bit decode into `tinyasr::Models::load`).

**Datasets (100% disjoint from the 100-clip `PolyAI/minds14` `[0..24]` Hessian calibration split):**
- **EN**: LibriSpeech `dev-clean` (`73` clips, `481.04 s`, `1,150` reference words)
- **ES / IT / PT**: Held-out `PolyAI/minds14` `[25..44]` (`20` clips per language: `353` ES words / `184.4 s`, `389` IT words / `265.4 s`, `315` PT words / `180.4 s`)
- **Encoder Parity (`ls10_cos` / `SNR`)**: Mean activation cosine similarity and dB SNR vs FP32 teacher across 10 LibriSpeech utterances (`utt_000..utt_009`) on RTX 4090.

| Model / Variant | Quantization Policy (61.94M runtime params) | Raw Size | `.gz` Size | Compression vs Runtime FP32 (`247.78 MB`) | EN WER / CER (LibriSpeech) | ES WER (Minds14) | IT WER (Minds14) | PT WER (Minds14) | Enc Cos / SNR (`ls10`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP32 Baseline** (upstream) | Float32 runtime tensors (`263.82 MB` full `.safetensors`) | `247.78 MB` | — | `1.00×` | `8.17% / 3.16%` | `13.60%` | `9.25%` | `13.65%` | `1.0000 / ∞` |
| **Upstream INT4 QAT** (`.tzf`) | Full-dataset QAT INT4 (`TelegramMessenger/TinyASR`) | `36.92 MB` | `32.20 MB` | `7.69×` (gz) | `8.78% / 3.88%` | `13.88%` | `11.05%` | `14.92%` | `0.9793 / 13.86 dB` |
| **`en-es-it-pt-phoenix2-g128.pqta.gz`** *(Flagship)* | **270/270 enc linears: `2P-Phoenix-2 GPTQ` (`3.20 bpw`, `g=128`)**; embed/dec/joiner/eou: `Int8PerRowQ24` | **`35.08 MB`** (`95.0%` of INT4) | **`33.27 MB`** | **`7.06×` raw / `7.45×` gz** (`7.93×` vs ckpt) | **`10.35% / 4.90%`** | **`14.73%`** | **`9.77%`** | `18.10%` | `0.8880 / 6.78 dB` |
| **`en-es-it-pt-phoenix2-g64.pqta.gz`** | 270/270 enc linears: `2P-Phoenix-2 GPTQ` (`3.20 bpw`, `g=64`); embed/dec/joiner: `Int8PerRowQ24` | `39.22 MB` | `36.16 MB` | `6.32×` raw / `6.85×` gz | `10.96% / 5.30%` | `14.16%` | `10.03%` | `18.10%` | **`0.9003 / 7.28 dB`** |
| **`en-es-it-pt-spqt1-ff-int8.pqta.gz`** | 90 FF (`55.2%` of model): **`1P-SPQT` (`1.60 bpw`, `g=64`)**; attn/conv/embed/dec/joiner: `Int8PerRowQ24` | `40.52 MB` | `36.74 MB` | `6.11×` raw / `6.74×` gz | **`10.00% / 4.49%`** | `15.58%` | `12.60%` | `22.54%` | `0.8356 / 5.07 dB` |
| **`en-es-it-pt-fracture-hybrid-g32.pqta.gz`** | 90 FF: `1P-SPQT` (`1.60 bpw`, `g=64`) + 180 attn/conv: `2P-Phoenix-2 GPTQ` (`3.20 bpw`, `g=32`) | **`32.87 MB`** (`89.0%` of INT4) | **`29.82 MB`** (`92.6%` of INT4) | **`7.54×` raw / `8.31×` gz** (`8.85×` vs ckpt) | `15.57% / 8.76%` | `17.00%` | `11.57%` | `28.57%` | `0.7639 / 3.73 dB` |
| *Negative Ablation (not shipped)*: `1P-SPQT` all-enc PTQ | 270/270 enc linears: `1P-SPQT GPTQ` (`1.60 bpw`, `g=64`, no QAT) | `24.63 MB` | `22.23 MB` | `10.06×` raw / `11.15×` gz | `97.91% / 98.19%` *(collapsed)* | `67.99%` | `70.18%` | `84.13%` | `0.3594 / 0.20 dB` |

### Separate-PC Full-Dataset Replication (Teammate Joe · Intel i9-13900K · 2,309 Unseen Clips)

Re-run by a teammate (Joe) on a separate PC (Intel Core i9-13900K):
- **Exact small-split replication (`en-es-it-pt-phoenix2-g128.pqta.gz`):** matched all four reported WERs to the hundredth of a percent (`EN 10.35%`, `ES 14.73%`, `IT 9.77%`, `PT 18.10%`), `~2.1×` faster VAD, `66.97%` silence chunks skipped, and verified `0` floating-point instructions in `tinyasr-pq-augment`.
- **Expanded full-dataset test (`2,309` unseen clips — rest of `PolyAI/minds14` + `658` more LibriSpeech `dev-clean` clips):** shows that the 20-clip Italian advantage was small-sample variance; at full dataset scale, our 47-second PTQ flagship **virtually ties Telegram's full-dataset QAT INT4 on Italian and Spanish** while trailing modestly on English and Portuguese:

| Language | Unseen Clips | `en-es-it-pt-phoenix2-g128.pqta` (47s PTQ) | Upstream Telegram QAT INT4 (`.tzf`) | Delta |
|---|---:|---:|---:|---:|
| **IT** (`minds14`) | `651` | **`13.96%`** | `13.71%` | `+0.25%` *(virtual tie)* |
| **ES** (`minds14`) | `441` | **`29.99%`** | `29.75%` | `+0.24%` *(virtual tie)* |
| **EN** (`LibriSpeech dev-clean`) | `658` | `6.83%` | `5.27%` | `+1.56%` |
| **PT** (`minds14`) | `559` | `29.34%` | `27.17%` | `+2.17%` |

**Key takeaway:** Pure 47-second RTX 4090 Hessian-compensated `2P-Phoenix-2` (`g=128`) compresses the 61.94M-parameter multilingual Zipformer2 to **`35.08 MB` raw** (`5.0%` smaller than upstream INT4 raw) and **matches full-dataset QAT INT4 within `0.25%` on full Italian (`651` clips) and Spanish (`441` clips)** — using only 100 calibration clips and zero training data from YODAS v3.

---

## Zero-Float `PQ-VAD` (`baye-ear-core`) & `QuantTern` Acoustic Benchmarks

Measured via 3-trial median (`benchmarks/vad_compare_median3.json`) on a `465.195 s` (`7.75 min`) continuous 16 kHz stream (`15` LibriSpeech utterances interleaved with `20 s` room-noise gaps, `68.79%` silence, `beam=4`, `threads=8`):

| Metric | Silero ONNX VAD (Upstream Baseline) | `PQ-VAD` (`tinyasr-pq-augment`, `FP_OPS = 0`) | Delta |
|---|---:|---:|---:|
| **Model / State Size** | `2,204,103 B` (`2.20 MB` ONNX) | **`< 256 B`** (`EarAnalyzer`, compile-time asserted) | **`> 8,500×` smaller** |
| **Emitted FP/FPU Machine Ops** | Float32 ONNX graph | **`0` / `7,300` x86_64 instructions** (`--no-default-features --release`) | **`FP_OPS = 0`** |
| **VAD Wall Time (3-trial median, 465.2 s audio)** | `238.47 ms` (`234.26 / 238.47 / 239.00 ms`) | **`112.03 ms`** (`107.88 / 112.03 / 112.69 ms`, **`~3.85 µs / 16 ms frame`**) | **`2.13×` faster** (`4,152×` RT) |
| **Silero Chunks Run** | `14,537` chunks | **`4,802`** chunks (`16` speech segments woken) | **`66.97%` skipped** |
| **End-to-End ASR Wall Time (3-trial median)** | `2,206.91 ms` (`2156.7 / 2206.9 / 2223.1 ms`) | **`2,053.40 ms`** (`2031.8 / 2053.4 / 2106.7 ms`) | **`1.06×` faster** |
| **15-Clip Stream WER (`335` ref words)** | `10.45%` (`35 / 335` errors; separate-PC INT4 run: `33 / 335`) | **`9.25%`** (`31 / 335` errors; separate-PC INT4 run: `33 / 335`) | **No accuracy loss** *(minor boundary variance on 15-clip stream; exact `33/335` parity on separate-PC check)* |

### Live `QuantTern` (`qt:xx`) Zero-Float Prosody Sample (`utt_000.wav`, `5.855 s`)

Zero-float analysis latency: **`3.01 ms`** (`1,946×` realtime), emitting exact utterance & per-word prosody without a single FPU instruction (`benchmarks/annotate_sample.jsonl`):

```json
{
  "wav": "eval_data/librispeech/utt_000.wav",
  "dur_s": 5.855,
  "pq_analyze_us": 3008.3,
  "pq_active_frames": 319,
  "pq_total_frames": 365,
  "pitch_hz": 125,
  "warmth_q12": 5260,
  "centroid_hz": 1774,
  "rms_q15": 1771,
  "salience_permille": 10,
  "noise_class": "quiet",
  "qt": "qt:55",
  "text": "Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel."
}
```

---

## `g8t.is` Hardware-Verified Capsule Provenance

Leaf integer kernels in `crates/tinyasr-pq-augment` are pinned in [`crates/tinyasr-pq-augment/g8t.lock.toml`](crates/tinyasr-pq-augment/g8t.lock.toml) against open zero-auth capsules on [`g8t.is`](https://g8t.is) (`advisory_only: true`, `authorizes_device_install: false`, `0` quarantined capsules):

| Capsule | ID | Signature | Evidence Level | Role |
|---|---|---|---|---|
| `crc32` | `075e67d06ade2f4d8c620e43d169fa82` | `(&[u8])->u32` | `sample_and_boundary80` | `PQTA01` header/body/tensor IEEE CRC32 |
| `unpack_5_trits_base243` | `07eff900be763765380dc889fd524985` | `(u8)->[i8;5]` | `exhaustively_checked(256)` | Canonical Base-243 5-trit unpack (`0..=242`) |
| `pack_5_trits_base243` | `a32f837266521437c9a5ea6b9e1a0890` | `([i8;5])->u8` | `sample_and_boundary80` | Canonical Base-243 5-trit packer |
| `mlxquant_tqir_base243_dot5_i64` | `ee7844d114d4b9bfc430118144c64ead` | `(u8,i64×5)->i64` | `sample_and_boundary80` | Branchless 5-lane ternary dot product |
| `fast_isqrt_u32` | `528f05555b124561d585ae9cb9351587` | `(u32)->u32` | `sample_and_boundary80` | Integer square root for RMS/energy |
| `log2_q5_u64` | `2da3790ba6a364d2e18ed496729c339c` | `(u64)->i32` | `sample_and_boundary80` | Piecewise-linear Q5 log2 for dB/SNR |

---

## Honest Caveats & Limitations

1. **Post-Training Quantization vs Full-Dataset QAT:** Upstream `en-es-it-pt.tzf.gz` was trained with full-dataset INT4 QAT on YODAS v3. Our `PQTA01` archives are pure post-training quantized in `~47 s` on 1× RTX 4090 using 100 `PolyAI/minds14` clips. On the expanded separate-PC full-dataset check (`2,309` unseen clips, re-run by teammate Joe), flagship `en-es-it-pt-phoenix2-g128.pqta.gz` virtually ties upstream QAT INT4 on Italian (`13.96%` vs `13.71%`, `651` clips) and Spanish (`29.99%` vs `29.75%`, `441` clips), while trailing by `+1.56%` on English (`6.83%` vs `5.27%`, `658` clips) and `+2.17%` on Portuguese (`29.34%` vs `27.17%`, `559` clips).
2. **Runtime Decode Kernel (`pqta-eval`):** `tinyasr-pq-bench pqta-eval` currently verifies CRC32/Base-243 and performs zero-float Q24→IEEE-754 bit decoding (`~57 ms` parse + `~194 ms` dequant) into upstream `tinyasr`'s FP32 TZF3 runtime, so decode RTF is `~0.021` (`~46×` realtime on 8 CPU threads) compared to upstream INT4's fused AVX2/NEON SIMD kernel (`0.015`, `~66×` realtime). Native fused Base-243 `PQTA01` SIMD GEMV inside `tinyasr` is planned follow-up work (`PqtaTensor::matvec_q15` in `tinyasr-pq-augment` is the zero-float reference implementation).
3. **Why Full-Encoder 1-Plane `1.60 bpw` PTQ Is Not Shipped:** Quantizing all `270` encoder linear layers to single-plane `1P-SPQT` (`1.60 bpw`) without multi-epoch YODAS QAT collapses to `97.91%` EN WER. Restricting `1P-SPQT` to the `90` `feed_forward` matrices (`55.2%` of total weights) stays clean (`10.00%` EN WER in `en-es-it-pt-spqt1-ff-int8.pqta.gz`).
4. **Metadata Template Requirement:** `PQTA01` archives store tensor payloads only. To run `tinyasr-pq-bench pqta-eval`, provide an upstream `en-es-it-pt.tzf` (decompressed from `TelegramMessenger/TinyASR` `models/en-es-it-pt.tzf.gz`) and `silero_vad.onnx` (from `models/silero_vad.onnx.gz`) for tokenizer/config metadata.

---

## SHA-256 Checksums

See [`SHA256SUMS.txt`](SHA256SUMS.txt):

| File | Bytes | SHA-256 |
|---|---:|---|
| `models/en-es-it-pt-phoenix2-g128.pqta.gz` | `33,266,573` | `1382e5089d49489e64166b61bb4ee67bb07a8cc2be69ad005c90d77ad5855da2` |
| `models/en-es-it-pt-phoenix2-g64.pqta.gz` | `36,155,304` | `9afe76cde3ae81c7bcf7b44c1ec22ae71feb91a141bf54821472a6fffcac9ca4` |
| `models/en-es-it-pt-spqt1-ff-int8.pqta.gz` | `36,740,645` | `640b383d06ac918be2a22b72b41108a1b410d827cf079e72f6f10033e17bdbe4` |
| `models/en-es-it-pt-fracture-hybrid-g32.pqta.gz` | `29,818,638` | `99d259f473beed624057cd516cd53c481a7f93785d1487a4070262c49301c9d8` |

---

## Quick Start & Reproduction

### 1. Clone the Code Repo (`~80 KB`) & Download a Model

```bash
# Clone the lightweight Rust crates, scripts & benchmarks from GitHub:
git clone https://github.com/8b-is/tinyasr-spqt-pq.git
cd tinyasr-spqt-pq

# Download the flagship model + checksums from Hugging Face and verify SHA-256:
hf download eightb/tinyasr-spqt-pq models/en-es-it-pt-phoenix2-g128.pqta.gz SHA256SUMS.txt --local-dir .
grep phoenix2-g128 SHA256SUMS.txt | sha256sum -c -
gunzip -k models/en-es-it-pt-phoenix2-g128.pqta.gz
```

### 2. Test & Lint the Zero-Float `#![no_std]` Rust Crate

```bash
# Sparse-clone only the Rust source of upstream tinyasr (~355 KB wire transfer instead of 2 GB full repo; verified against c2e03f26):
git clone --depth 1 --filter=blob:none --sparse https://github.com/dkaraush/tinyasr.git upstream/dkaraush-tinyasr
git -C upstream/dkaraush-tinyasr sparse-checkout set src include

# Verify zero-float #![no_std] core crate + workspace bench harness (Rust >= 1.85):
cargo test -p tinyasr-pq-augment --no-default-features
cargo test --workspace
cargo clippy -p tinyasr-pq-augment --no-default-features --all-targets -- -D warnings
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release --workspace
```

### 3. Verify `PQTA01` Container Integrity (CRC32 + Base-243) & Run Inference

```bash
# Verify header/body/tensor CRC32 and Base-243 (0..=242) byte validity:
target/release/tinyasr-pq-bench verify-pqta models/en-es-it-pt-phoenix2-g128.pqta

# Pull upstream tokenizer template + Silero VAD from TelegramMessenger/TinyASR:
hf download TelegramMessenger/TinyASR models/en-es-it-pt.tzf.gz models/silero_vad.onnx.gz --local-dir upstream/hf-tinyasr
gunzip -kf upstream/hf-tinyasr/models/en-es-it-pt.tzf.gz upstream/hf-tinyasr/models/silero_vad.onnx.gz

# Evaluate a list of 16 kHz PCM16 WAVs directly from the .pqta archive:
target/release/tinyasr-pq-bench pqta-eval \
  models/en-es-it-pt-phoenix2-g128.pqta \
  upstream/hf-tinyasr/models/en-es-it-pt.tzf \
  upstream/hf-tinyasr/models/silero_vad.onnx \
  en 4 8 wav_list.txt out.jsonl

# Emit zero-float QuantTern qt:xx prosody & per-word pitch/warmth/centroid annotations:
target/release/tinyasr-pq-bench annotate \
  upstream/hf-tinyasr/models/en-es-it-pt.tzf \
  upstream/hf-tinyasr/models/silero_vad.onnx \
  en 4 8 sample.wav
```

### 4. Re-build `.pqta` Archives from Upstream FP32 Checkpoint

```bash
hf download TelegramMessenger/TinyASR --include "checkpoints/float32/en-es-it-pt/*" --include "train/*" --local-dir upstream/hf-tinyasr
python3 scripts/build_release_artifacts.py
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Preserves full upstream attribution to [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) (`dkaraush/tinyasr`).
