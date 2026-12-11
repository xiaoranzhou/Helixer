# Building and Running Helixer with Docker / Apptainer

`docker/Dockerfile` builds a self-contained image with **Helixer** and **HelixerPost (`v0.4.0`)** on `python:3.10`–`3.14` (`bookworm`).

## Build
```bash
# NVIDIA CUDA GPU (recommended: Python 3.12, bundles CUDA 12 / cuDNN 9 via pip)
docker build -f docker/Dockerfile \
  --build-arg PYTHON_VERSION=3.12 --build-arg HELIXER_EXTRA="[gpu]" \
  -t helixer:py312-gpu .

# CPU-only (Linux x86_64 or arm64)
docker build -f docker/Dockerfile \
  --build-arg PYTHON_VERSION=3.12 --build-arg HELIXER_EXTRA="" \
  -t helixer:py312-cpu .
```

## Run Without Copying Data (Near-Native Performance)
Mount input FASTAs and models read-only (`:ro`), mount only the output directory read-write (`:rw`), and point `--temporary-dir` at RAM-backed tmpfs (`/ramtmp` or `/dev/shm`) to avoid overlayfs/NFS overhead on intermediate `.h5` files:

```bash
# Linux NVIDIA GPU (Docker)
docker run --rm --gpus '"device=0"' -u "$(id -u):$(id -g)" --ipc=host \
  --tmpfs /ramtmp:rw,size=32g \
  -v /host/genomes:/data:ro -v /host/models:/models:ro -v /host/out:/out:rw \
  helixer:py312-gpu Helixer.py \
    --fasta-path /data/genome.fa --lineage land_plant \
    --downloaded-model-path /models --temporary-dir /ramtmp \
    --compression none --batch-size 72 --post-threads 0 \
    --gff-output-path /out/genome.gff3

# HPC GPU node (Apptainer / Singularity)
CUDA_VISIBLE_DEVICES=0 apptainer exec --nv --no-home \
  --bind /host/genomes:/data:ro --bind /host/models:/models:ro \
  --bind /host/out:/out:rw --bind /dev/shm:/ramtmp:rw \
  helixer_py312_gpu.sif Helixer.py \
    --fasta-path /data/genome.fa --lineage land_plant \
    --downloaded-model-path /models --temporary-dir /ramtmp \
    --compression none --batch-size 72 --post-threads 0 \
    --gff-output-path /out/genome.gff3
```

*Notes: On low-RAM hosts, omit `--tmpfs` and use `--compression gzip --temporary-dir /tmp`. On Apple Silicon macOS, Docker runs inside a Linux VM without Metal GPU access — run natively (`pip install '.[metal]'`, see [helixer_on_macOS.md](helixer_on_macOS.md)) instead.*
