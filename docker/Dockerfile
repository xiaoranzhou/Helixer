# Multi-stage Dockerfile for Helixer + HelixerPost (Python 3.10-3.14, GPU or CPU).
# See docs/docker.md for build and zero-copy run examples.
ARG PYTHON_VERSION=3.12
ARG HELIXER_POST_REF=v0.4.0

FROM rust:1-bookworm AS post-builder
ARG HELIXER_POST_REF
RUN apt-get update && apt-get install -y --no-install-recommends \
        libhdf5-dev pkg-config git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && cargo install --locked --git https://github.com/usadellab/HelixerPost --tag "${HELIXER_POST_REF}" \
    && strip /usr/local/cargo/bin/helixer_post_bin

FROM python:${PYTHON_VERSION}-bookworm
ARG HELIXER_EXTRA="[gpu]"

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        libhdf5-103-1 libhdf5-hl-100 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=post-builder /usr/local/cargo/bin/helixer_post_bin /usr/local/bin/helixer_post_bin
WORKDIR /opt/helixer
COPY . /opt/helixer
RUN python3 -m pip install --upgrade pip \
    && python3 -m pip install --no-cache-dir ".${HELIXER_EXTRA}"

WORKDIR /work
ENTRYPOINT []
CMD ["Helixer.py", "--help"]
