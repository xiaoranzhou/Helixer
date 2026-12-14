# Performance of Helixer v0.3.8 on Apple Silicon (Mac Studio M3 Ultra) (RTX6000 run is not done by me)  

End-to-end benchmark of **Helixer `v0.3.8`** + **HelixerPost `v0.4.0`** across all five plant genomes from [docs/performance.md](performance.md) (*A. thaliana* `142.5 Mb` through *C. arabica* `1,185.7 Mb`, `2.73 Gb` combined), comparing **Mac Studio M3 Ultra** (Metal GPU) against `usadellab`'s **NVIDIA RTX PRO 6000 Blackwell + Intel Xeon E5-2690 v4** reference runs.

> **Test system:** Mac Studio (`Mac15,14`), Apple M3 Ultra (32-core CPU, 80-core Metal GPU, **512 GB unified memory** at `800 GB/s`, high-speed internal Apple NVMe SSD), macOS 26.6.1.  
> **Run protocol:** Every genome ran on **Metal GPU** under an automated low-traffic + idle-GPU gate (`load1 <= 8.0`, CPU `<= 25%`, GPU `<= 10%`, idle GPU memory `<= 3.0 GiB`) using the exact nuclear-chromosome FASTAs from `v0.3.8`.  
> **Codebase:** Everything below runs directly with standard `Helixer.py` via the minimal core changes in **PR 1 (`pr/1-py312-metal-streaming`, 6 core files, `+74 / -26` lines)** — no separate Mac wrapper script is needed.

---

## 1. Why Apple Silicon Performs Well on Helixer

Helixer's 3-step pipeline (`fasta2h5.py` → `HybridModel.py` → `helixer_post_bin`) is shaped heavily by memory capacity and data movement across storage, RAM, CPU, and GPU:

- **Large integrated unified memory (`512 GB` shared pool):** CPU and 80-core Metal GPU share the same physical memory with zero PCIe host↔device copies. Even at RTX-matched GPU memory (`<= 16.8 GiB`), unified RAM lets streaming inference and multi-core post-processing stay saturated; when more memory is available, scaling up batch size unlocks even higher throughput.
- **High CPU ↔ GPU ↔ RAM memory bandwidth (`800 GB/s`):** Feeding sequence chunks into Metal and writing predictions back avoids discrete PCIe bottlenecks, sustaining `95% – 96%` active GPU utilization across genomes from `142 Mb` up to `1.19 Gb`.
- **Fast internal NVMe SSD + high CPU throughput:** Staging multi-gigabyte FASTAs and uncompressed HDF5 intermediates (`--compression none`) in fast local NVMe + OS RAM cache and decoding candidate loci across fast Apple Silicon cores accelerates every stage of the pipeline.

---

## 2. Speed Comparison Across All 5 Genomes

We compare **three** clean Apple Silicon operating points of standard `Helixer.py` against the published RTX PRO 6000 + Xeon `v0.3.8` baseline (`16.8 GiB` VRAM, `2.1 – 3.1 GiB` Host RSS):

1. **1:1 Fair Parity (headline comparison, identical CLI flags):** `Helixer.py` with identical [docs/performance.md](performance.md) settings (`--batch-size 32`, `--compression gzip`, `--post-threads 4`, `--post-max-in-flight-mbp 4.0`, with PR 1's `Blosc(blocksize=262144)` fix). Finishes all 5 genomes in **`104.73 min` vs `176.99 min`** — a fair **`1.66× – 1.88×` (< 2×; `1.69×` combined)** speedup using **`6.8 – 8.1 GiB` net GPU memory** (less than half of RTX PRO 6000's `16.8 GiB` VRAM) and **`2.5 – 4.9 GiB` Host RSS**.
2. **RTX-Memory-Matched Streaming (`--compression none --batch-size 72 --post-threads 0`):** Streams `data/X` directly from uncompressed HDF5 (no full-genome RAM preload, enabled natively in PR 1) at `batch_size=72`, staying **strictly within RTX PRO 6000's `16.8 GiB` GPU memory (`14.2 – 16.8 GiB` net)** and **`3.1 – 4.5 GiB` Host RSS** (`7.5 GiB` on 1.19 Gb *C. arabica*) while finishing all 5 genomes in **`46.78 min`** (**`3.63× – 4.27×`, `3.78×` combined**). *(Plain PR 1 `Helixer.py` verified on full *A. thaliana* TAIR12 at `2.76 min`, `3.26 GiB` RSS, `0` diffs.)*
3. **High-Memory (`--compression none --batch-size 256 --post-threads 0`):** Scales batch size to `256` to finish all 5 genomes in **`34.67 min`** (**`4.91× – 5.60×`, `5.11×` combined**), **requiring `~40 GiB` (`38.8 – 39.3 GiB` net)** real GPU memory plus `8.4 – 17.9 GiB` Host RSS.

![Wall time per step across 5 plant genomes](img/helixer_mac_summary.png)

| Genome (Size) | RTX 6000 + Xeon (`b32/4t`, `16.8 GiB`) | M3 **1:1 Fair Parity** (`b32/4t`, `gzip`, `6.8–8.1 GiB` GPU) | M3 **Low-Memory Streaming** (`b72/0t`, `none`, `<=16.8 GiB` GPU) | M3 **High-Memory** (`b256/0t`, `none`, `~39 GiB` GPU) |
| :--- | ---: | ---: | ---: | ---: |
| ***A. thaliana*** (`142.5 Mb`) | `10.37 m` | **`5.50 m` (1.88×)** | `2.43 m` (4.27×) | `1.85 m` (5.60×) |
| ***O. brachyantha*** (`258.9 Mb`) | `18.02 m` | **`10.73 m` (1.68×)** | `4.58 m` (3.94×) | `3.47 m` (5.19×) |
| ***S. viridis*** (`396.4 Mb`) | `26.82 m` | **`16.12 m` (1.66×)** | `6.88 m` (3.90×) | `5.02 m` (5.34×) |
| ***C. sativa*** (`745.9 Mb`) | `47.25 m` | **`27.38 m` (1.73×)** | `12.39 m` (3.81×) | `9.16 m` (5.16×) |
| ***C. arabica*** (`1,185.7 Mb`) | `74.54 m` | **`45.01 m` (1.66×)** | `20.51 m` (3.63×) | `15.17 m` (4.91×) |
| **Combined (`2,729.4 Mb`)** | **`176.99 m`** | **`104.73 m` (1.69×)** | **`46.78 m` (3.78×)** | **`34.67 m` (5.11×)** |

*(Note: RTX PRO 6000's published `v0.3.8` run used default `batch_size=32` under TensorFlow 2.15 with startup Blackwell kernel compilation; on large genomes like *C. arabica*, startup overhead is negligible and steady-state speedups hold at `1.66×` fair parity / `3.63×` RTX-memory-matched / `4.91×` high-memory. Note also that PR 1's `--compression none` + streaming + `/dev/shm` accelerates Linux NVIDIA L40S GPUs by `1.64×` on *A. thaliana*: `256.2 s → 156.3 s`.)*

---

## 3. Peak Memory Profile (Host RSS & Net GPU Memory)

All four configurations measured cleanly under the idle-GPU gate (`0.5 – 1.0 GiB` OS baseline):

![Peak host RSS and net GPU memory across 5 plant genomes](img/mac_vs_rtx6000_5genomes_memory.png)

| Genome | RTX Host RSS / VRAM | M3 1:1 Fair Parity RSS / Net GPU | M3 Low-Mem (`b72`, `none`) RSS / Net GPU | M3 High-Mem (`b256`, `none`) RSS / Net GPU |
| :--- | ---: | ---: | ---: | ---: |
| ***A. thaliana*** (`142.5 Mb`) | `2.07` / `16.8 GiB` | `3.00` / **`6.8 GiB`** | `3.15` / **`14.2 GiB`** | `8.44` / `38.8 GiB` |
| ***O. brachyantha*** (`258.9 Mb`) | `2.21` / `16.8 GiB` | `2.54` / **`7.8 GiB`** | `4.14` / **`15.6 GiB`** | `10.66` / `39.3 GiB` |
| ***S. viridis*** (`396.4 Mb`) | `2.38` / `16.8 GiB` | `3.48` / **`7.8 GiB`** | `4.54` / **`15.9 GiB`** | `10.92` / `38.8 GiB` |
| ***C. sativa*** (`745.9 Mb`) | `2.74` / `16.8 GiB` | `3.95` / **`7.8 GiB`** | `3.62` / **`16.8 GiB`** | `13.79` / `39.3 GiB` |
| ***C. arabica*** (`1,185.7 Mb`) | `3.14` / `16.8 GiB` | `4.87` / **`8.1 GiB`** | `7.54` / **`16.3 GiB`** | `17.89` / `39.3 GiB` |

*(PR 1 sets `blocksize=262144` directly on `numcodecs.blosc.Blosc` in `HelixerModel.py`, raising float16 DNA compression on ARM64 from `1.9× → 14.7×` and cutting *C. arabica* 1:1 Fair Parity Host RSS from `11.85 GiB` down to `4.87 GiB` automatically.)*

---

## 4. Accuracy & Output Parity

- **Within Apple Silicon (all three Mac modes):** **`0 / 2,556,053` GFF3 feature-line differences** across all five genomes (`1:1 Fair Parity`, `b72` streaming, and `b256` produce identical coordinates; raw file MD5s differ only in comment headers).
- **Cross-backend (Apple M3 Ultra Metal vs NVIDIA RTX PRO 6000 CUDA `v0.3.8`):**
  - **Raw GFF3 file MD5s do not match** between Metal and CUDA due to header metadata and rare floating-point rounding flips at `float16` prediction midpoints (reproduced locally by `verify_gpu_float16_boundary.py`).
  - **Gene counts and 1-bp CDS counts match `docs/performance.md` exactly on all 5 genomes** (`175,510` total genes), and TAIR12 GffCompare matches every published Recall/Precision/F1 value to the last digit (`Base 95.9/95.0`, `Exon 91.6/89.1`, `Intron 93.8/91.1`, `Intron chain 72.0/70.6`, `Gene 74.6/72.9`).
  - **Per-genome coordinate comparison (`2,555,983 / 2,556,053` feature lines identical = `99.9973%`):**

| Genome | Genes (Mac / RTX) | 1-bp CDS (Mac / RTX) | CDS Coordinate Diffs vs RTX | UTR Boundary Diffs vs RTX |
| :--- | ---: | ---: | :--- | :--- |
| ***A. thaliana*** (`142.5 Mb`) | `27,497` / `27,497` | `357` / `357` | **`0` (identical)** | 1 locus: 5' UTR shifted by `4 bp` |
| ***O. brachyantha*** (`258.9 Mb`) | `27,852` / `27,852` | `764` / `764` | **`2` CDS** in 1 gene (`NC_023167.2`: `4647637→4647627` & `4648935→4648933`, `+12 bp` in-frame) | 2 loci: 3' UTR (`+2 bp`, `-1 bp`) |
| ***S. viridis*** (`396.4 Mb`) | `36,175` / `36,175` | `1,027` / `1,027` | **`0` (identical)** | 2 loci: 3' UTR |
| ***C. sativa*** (`745.9 Mb`) | `24,712` / `24,712` | `622` / `622` | **`0` (identical)** | 1 locus: 5' UTR |
| ***C. arabica*** (`1,185.7 Mb`) | `59,274` / `59,274` | `3,044` / `3,044` | **`0` (identical)** | 11 loci (`6` 5' UTR, `5` 3' UTR) |

---

## 5. Runtime Compatibility & Standard `Helixer.py` Usage (PR 1–3)

Install with `pip install -e '.[metal]'` on Apple Silicon macOS (or `pip install -e '.[gpu]'` on Linux NVIDIA CUDA):

| Python | macOS Apple Silicon (`'.[metal]'`) | Linux NVIDIA CUDA (`'.[gpu]'`) | Verified Tests |
| :--- | :--- | :--- | :---: |
| **3.10 – 3.11** | `tensorflow==2.15.1` + `tensorflow-metal==1.1.0` (**Metal GPU**) | `tensorflow[and-cuda]==2.15.1` (**CUDA GPU**) | **PASS** (`5/5` cross-platform + container sweep) |
| **3.12** *(recommended)* | `tensorflow==2.18.1` + `tf-keras==2.18.0` + `tensorflow-metal==1.2.0` (**Metal GPU**) | `tensorflow[and-cuda]==2.22.0` + `tf-keras` (**CUDA GPU**) | **`101/101` pytest** + `5/5` cross-platform + full 5 genomes |
| **3.13 – 3.14** | `tensorflow==2.22.0` + `tf-keras` (**CPU-only**, no Metal wheel >3.12) | `tensorflow[and-cuda]==2.22.0` + `tf-keras` (**CUDA GPU**) | **PASS** (full L40S GPU + native Py 3.14 CPU) |

### Running Standard `Helixer.py` on Apple Silicon (Zero Wrapper Needed)

```bash
# 1. Universal / 16 GB Mac safe default (1:1 Fair Parity: ~1.7x, 6.8-8.1 GiB GPU, 2.5-4.9 GiB RSS)
Helixer.py --lineage land_plant --fasta-path genome.fa --species Athal --gff-output-path out.gff3

# 2. RTX-memory-matched streaming mode (<=16.8 GiB net GPU, ~3.8x speedup on 32+ GB Macs)
Helixer.py --lineage land_plant --fasta-path genome.fa --species Athal \
  --compression none --batch-size 72 --post-threads 0 --post-max-in-flight-mbp 16 \
  --gff-output-path out.gff3

# 3. High-memory throughput mode (~39 GiB net GPU, ~5.1x speedup on 64-512 GB Macs)
Helixer.py --lineage land_plant --fasta-path genome.fa --species Athal \
  --compression none --batch-size 256 --post-threads 0 --post-max-in-flight-mbp 16 \
  --gff-output-path out.gff3
```

### Related Docs
- [docs/performance.md](performance.md) — Official Linux NVIDIA RTX PRO 6000 reference benchmarks.
- [docs/helixer_on_macOS.md](helixer_on_macOS.md) — macOS Metal installation guide.
- [docs/docker.md](docker.md) — Linux Docker & HPC Apptainer usage guide.
