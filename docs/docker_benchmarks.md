# Helixer Docker & Cross-Platform Benchmark Report

Verified compatibility (**25/25 container runs + native macOS**) and real-time wall-clock performance across **Linux NVIDIA L40S GPU (HPC Apptainer)**, **Linux x86_64 CPU (Docker)**, and **Apple Silicon M3 Ultra (native macOS Metal/CPU vs Docker `arm64`)** for Helixer `v0.3.8` with PR 1 (`pr/1-py312-metal-streaming`) and PR 2 (`docker/Dockerfile`).

Every passing container verified: clean `pip install`, `Blosc(blocksize=262144)` (`14.7×` float16 DNA ratio), `fasta2h5.py` + `HybridModel.py` prediction in **both** `--compression none` (streaming `data/X`) and `--compression gzip` (`0.0` max abs diff), and an `AdamW` training step (`effective weight_decay = 3.5e-5`).

---

## 1. Compatibility Matrix (25/25 Container Runs PASS)

| Host / Accelerator | Container Image | Python | TensorFlow | Accelerator | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HPC GPU (`NVIDIA L40S 46 GB`, CUDA 13.0, Apptainer `1.5.5 --nv`)** | `python:3.10` (`pip install '.[gpu]'`) | `3.10.22` | `2.15.1` | 1× L40S CUDA | **PASS** |
| **HPC GPU (`NVIDIA L40S 46 GB`)** | `python:3.11` (`pip install '.[gpu]'`) | `3.11.18` | `2.15.1` | 1× L40S CUDA | **PASS** |
| **HPC GPU (`NVIDIA L40S 46 GB`)** | `python:3.12` (`pip install '.[gpu]'`) | `3.12.16` | `2.22.0` (`tf_keras`) | 1× L40S CUDA | **PASS** |
| **HPC GPU (`NVIDIA L40S 46 GB`)** | `python:3.13` (`pip install '.[gpu]'`) | `3.13.18` | `2.22.0` (`tf_keras`) | 1× L40S CUDA | **PASS** |
| **HPC GPU (`NVIDIA L40S 46 GB`)** | `python:3.14` (`pip install '.[gpu]'`) | `3.14.11` | `2.22.0` (`tf_keras`) | 1× L40S CUDA | **PASS** |
| **HPC GPU (`NVIDIA L40S 46 GB`)** | `tensorflow/tensorflow:2.15.0-gpu` | `3.11.0rc1` | `2.15.0` | 1× L40S CUDA | **PASS** |
| **HPC GPU (`NVIDIA L40S 46 GB`)** | `tensorflow/tensorflow:2.18.0-gpu`, `latest-gpu` | `3.11.x` | `2.18.0` / `2.22.0` | Docker GPU / Apptainer CPU* | **PASS** |
| **Linux x86_64 Server (Docker `29.10.1`)** | `python:3.10` – `python:3.14` | `3.10.22` – `3.14.11` | `2.15.1` / `2.22.0` | CPU | **PASS (5/5)** |
| **Linux x86_64 Server (Docker `29.10.1`)** | `python:3.12-slim` (zero `git`/`gcc`) | `3.12.16` | `2.22.0` (`tf_keras`) | CPU | **PASS** |
| **Linux x86_64 Server (Docker `29.10.1`)** | `ubuntu:24.04`, `tensorflow:2.15.0/2.18.0/latest` | `3.11–3.12` | `2.15–2.22` | CPU | **PASS (4/4)** |
| **Mac Studio M3 Ultra (Docker `29.0.1` `arm64`)** | `python:3.10` – `python:3.14`, `ubuntu:24.04`, `debian:bookworm` | `3.10–3.14` | `2.15.1` / `2.22.0` | CPU (Linux VM) | **PASS (7/7)** |
| **Mac Studio M3 Ultra (Native macOS `arm64`)** | Native `pip install '.[metal]'` | `3.11` / `3.12` / `3.14` | `2.15.1` / `2.18.1` / `2.22.0` | Metal GPU (`3.11–3.12`) / CPU (`3.14`) | **PASS (3/3)** |

*\*Under Apptainer `--nv`, host `LD_LIBRARY_PATH` overrides hide container `libcudnn.so.9` in `tensorflow:2.18.0-gpu` / `latest-gpu`; `python:3.12` + `pip install '.[gpu]'` bundles `nvidia-cudnn-cu12` cleanly inside Python site-packages and works on both Docker and Apptainer.*

---

## 2. Real-Time Wall-Clock Benchmarks: Clusters & Macs

### 2.1 Full *A. thaliana* TAIR12 (`142.5 Mb`) — HPC NVIDIA L40S 46 GB GPU (Idle `load=0.09`, zero-copy `:ro` FASTA mount)

| Runtime / Container Image | Mode / Batch / Temp Dir | Python | TF | `fasta2h5` | `HybridModel` | Total Wall Time | vs Native Best |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| **Native `Helixer-0.3.8-venv`** | `gzip`, `b32`, `/tmp` | `3.10.12` | `2.15.1` | `21.89 s` | `234.31 s` | `256.21 s` (`4.27 m`) | `+62.2%` |
| **Native `Helixer-0.3.8-venv`** | `none`, `b72`, `/tmp` | `3.10.12` | `2.15.1` | `6.46 s` | `161.66 s` | `168.12 s` (`2.80 m`) | `+6.4%` |
| **Native `Helixer-0.3.8-venv`** | `none`, `b72`, `/dev/shm` | `3.10.12` | `2.15.1` | `4.13 s` | `153.86 s` | **`157.99 s`** (`2.63 m`) | **`1.00×`** |
| `python:3.13` (`'.[gpu]'`) | `none`, `b72`, `/dev/shm` | `3.13.18` | `2.22.0` | `4.09 s` | `152.20 s` | **`156.29 s`** (`2.60 m`) | **`-1.1%` (faster)** |
| `python:3.12` (`'.[gpu]'`) | `none`, `b72`, `/dev/shm` | `3.12.16` | `2.22.0` | `4.08 s` | `153.18 s` | **`157.26 s`** (`2.62 m`) | **`-0.5%` (faster)** |
| `python:3.14` (`'.[gpu]'`) | `none`, `b72`, `/dev/shm` | `3.14.11` | `2.22.0` | `4.15 s` | `153.37 s` | **`157.52 s`** (`2.63 m`) | **`-0.3%` (faster)** |
| `python:3.10` (`'.[gpu]'`) | `none`, `b72`, `/dev/shm` | `3.10.22` | `2.15.1` | `4.39 s` | `155.23 s` | `159.62 s` (`2.66 m`) | `+1.0%` |
| `python:3.12` (`'.[gpu]'`) | `none`, `b72`, `/tmp` | `3.12.16` | `2.22.0` | `6.15 s` | `155.39 s` | `161.54 s` (`2.69 m`) | `+2.2%` |
| `python:3.11` (`'.[gpu]'`) | `none`, `b72`, `/dev/shm` | `3.11.18` | `2.15.1` | `4.58 s` | `157.53 s` | `162.11 s` (`2.70 m`) | `+2.6%` |
| `tensorflow/tensorflow:2.15.0-gpu` | `none`, `b72`, `/dev/shm` | `3.11.0rc1` | `2.15.0` | `4.22 s` | `173.80 s` | `178.02 s` (`2.97 m`) | `+12.7%` |
| `python:3.12` (`'.[gpu]'`) | `gzip`, `b32`, `/tmp` | `3.12.16` | `2.22.0` | `21.26 s` | `226.68 s` | `247.94 s` (`4.13 m`) | `-3.2%` vs native `gzip` |
| `tensorflow/tensorflow:2.15.0-gpu` | `gzip`, `b32`, `/tmp` | `3.11.0rc1` | `2.15.0` | `21.98 s` | `255.86 s` | `277.84 s` (`4.63 m`) | `+8.4%` vs native `gzip` |

### 2.2 *A. thaliana* Chr1 (`1.0 Mb` slice) — Mac Studio M3 Ultra & Linux x86_64 Server (Docker vs Native)

| Host & Runtime | Mode / Temp Dir | Python | TF | `fasta2h5` | `HybridModel` | Total Wall Time |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: |
| **Mac Native Metal GPU** | `none`, `b72`, `/tmp` | `3.12.13` | `2.18.1` | `0.32 s` | `5.31 s` | **`5.63 s`** |
| **Mac Native Metal GPU** | `none`, `b16`, `/tmp` | `3.12.13` | `2.18.1` | `0.39 s` | `10.19 s` | **`10.58 s`** |
| **Mac Native Metal GPU** | `none`, `b16`, `/tmp` | `3.11.18` | `2.15.1` | `0.40 s` | `10.76 s` | **`11.17 s`** |
| **Mac Native CPU-only** | `none`, `b16`, `/tmp` | `3.14.7` | `2.22.0` | `0.39 s` | `21.46 s` | **`21.86 s`** |
| Mac Docker `python:3.12` (`arm64`) | `none`, `b16`, `/tmp` (overlay) | `3.12.16` | `2.22.0` | `0.22 s` | `40.97 s` | `41.19 s` |
| Mac Docker `python:3.12` (`arm64`) | `none`, `b16`, `/hosttmp` (VirtioFS) | `3.12.16` | `2.22.0` | `0.35 s` | `41.75 s` | `42.10 s` |
| Mac Docker `python:3.14` (`arm64`) | `none`, `b16`, `/ramtmp` (tmpfs) | `3.14.11` | `2.22.0` | `0.27 s` | `41.99 s` | `42.25 s` |
| Mac Docker `python:3.13` (`arm64`) | `none`, `b16`, `/ramtmp` | `3.13.18` | `2.22.0` | `0.25 s` | `42.82 s` | `43.07 s` |
| Mac Docker `ubuntu:24.04` (`arm64`) | `none`, `b16`, `/ramtmp` | `3.12.3` | `2.22.0` | `0.24 s` | `43.84 s` | `44.08 s` |
| Mac Docker `python:3.11` (`arm64`) | `none`, `b16`, `/ramtmp` | `3.11.18` | `2.15.1` | `0.21 s` | `45.44 s` | `45.65 s` |
| Mac Docker `python:3.10` (`arm64`) | `none`, `b16`, `/ramtmp` | `3.10.22` | `2.15.1` | `0.22 s` | `45.94 s` | `46.16 s` |
| Mac Docker `debian:bookworm` (`arm64`) | `none`, `b16`, `/ramtmp` | `3.11.2` | `2.15.1` | `0.27 s` | `65.77 s` | `66.04 s` |
| **Linux x86_64 Native CPU** (4-core VPS) | `gzip` / `none`, `b16`, `/tmp` | `3.12.3` | `2.22.0` | `1.05–1.17 s` | `67.7–80.7 s` | **`68.8–81.9 s`** |
| Linux x86_64 Docker `python:3.10` | `none`, `b16`, `/ramtmp` | `3.10.22` | `2.15.1` | `1.05 s` | `68.30 s` | `69.35 s` |
| Linux x86_64 Docker `python:3.11` | `none`, `b16`, `/ramtmp` | `3.11.18` | `2.15.1` | `0.74 s` | `72.28 s` | `73.03 s` |
| Linux x86_64 Docker `python:3.12` | `none`, `b16`, `/hosttmp` (bind) | `3.12.16` | `2.22.0` | `1.06 s` | `72.57 s` | `73.63 s` |
| Linux x86_64 Docker `python:3.12` | `none`, `b16`, `/ramtmp` (tmpfs) | `3.12.16` | `2.22.0` | `1.06 s` | `77.29 s` | `78.35 s` |
| Linux x86_64 Docker `python:3.12` | `none`, `b16`, `/tmp` (overlay) | `3.12.16` | `2.22.0` | `0.92 s` | `81.10 s` | `82.02 s` |

---

## 3. Key Takeaways
1. **Zero Linux GPU container overhead:** `python:3.12`–`3.14` (`TF 2.22` + bundled CUDA 12/cuDNN 9) ran **`156.3–157.5 s`** on full `142.5 Mb` *A. thaliana* — **0.3%–1.1% faster than native TF 2.15 (`158.0 s`)**.
2. **`--compression none` + streaming + `/dev/shm` gives `1.64×` on NVIDIA L40S** (`256.2 s → 156.3 s`) with zero FASTA copying via read-only bind mounts.
3. **Avoid Docker on macOS for production runs:** Docker Desktop's Linux VM lacks Apple Metal passthrough (`~7.5×` slower than native Metal GPU and `~1.9×` slower than native macOS CPU); run natively on macOS instead (see [docs/mac_performance.md](mac_performance.md)).
