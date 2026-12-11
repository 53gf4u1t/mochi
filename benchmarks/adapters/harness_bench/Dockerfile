# Qihoo360 Harness-Bench OCI harness image for Mochi
# Install into a pinned Qihoo360/harness-bench checkout at: docker/harnesses/mochi/Dockerfile
FROM rust:1-slim-bookworm AS mochi-builder

ARG MOCHI_GIT_URL=https://github.com/53gf4u1t/mochi
ARG MOCHI_GIT_REF=main
RUN apt-get update \
    && apt-get install -y --no-install-recommends pkg-config libssl-dev clang g++ git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN CC=clang CXX=clang++ cargo install --git "${MOCHI_GIT_URL}" --branch "${MOCHI_GIT_REF}" --locked --root /opt/mochi

FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash ca-certificates curl git ripgrep sqlite3 rustc \
    && rm -rf /var/lib/apt/lists/*

COPY --from=mochi-builder /opt/mochi/bin/mochi /usr/local/bin/mochi
COPY entrypoint.sh /usr/local/bin/mochi-harnessbench-entrypoint.sh
RUN chmod +x /usr/local/bin/mochi /usr/local/bin/mochi-harnessbench-entrypoint.sh \
    && mochi --version

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/mochi-harnessbench-entrypoint.sh"]
