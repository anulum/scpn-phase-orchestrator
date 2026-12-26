# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Multi-stage Container Image

# ── Stage 1: Build Rust FFI extension ────────────────────────────
# Pin base images by digest for reproducible builds. Build the FFI wheel with
# the same CPython minor as the runtime image so the extracted extension imports.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS rust-builder

# A pipe fails the step when any command in it fails, not only the last one.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# rustup 1.29.4 installer from its versioned archive path; the digest is the one
# published beside it. The unversioned dist path always serves the newest rustup.
ENV CARGO_BUILD_JOBS=1 \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:$PATH \
    RUSTUP_INIT_SHA256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13

# The base image records the Debian snapshot it was built from. apt reads that
# snapshot instead of the moving archive, so the exact versions below stay
# installable and the stage installs the same packages on every build. Moving to
# newer packages means moving this date and the versions together.
ARG DEBIAN_SNAPSHOT=20261218T000000Z
RUN sed -i -E \
        -e "s|^URIs: http://deb\.debian\.org/debian\$|URIs: http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT}|" \
        -e "s|^URIs: http://deb\.debian\.org/debian-security\$|URIs: http://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT}|" \
        /etc/apt/sources.list.d/debian.sources && \
    grep -c "^URIs: http://snapshot\.debian\.org/" /etc/apt/sources.list.d/debian.sources | grep -qx 2 && \
    apt-get -o Acquire::Check-Valid-Until=false update && \
    apt-get install -y --no-install-recommends \
        build-essential=12.12 \
        ca-certificates=20250419+deb13u1 \
        curl=8.14.1-2+deb13u7 && \
    rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -fsSL \
        https://static.rust-lang.org/rustup/archive/1.29.4/x86_64-unknown-linux-gnu/rustup-init \
        -o /tmp/rustup-init && \
    echo "${RUSTUP_INIT_SHA256}  /tmp/rustup-init" | sha256sum -c - && \
    chmod +x /tmp/rustup-init && \
    /tmp/rustup-init -y --profile minimal --default-toolchain 1.101.0 && \
    rm /tmp/rustup-init

COPY requirements/ci-tools.txt /tmp/ci-tools.txt
RUN python -m pip install --no-cache-dir \
    --require-hashes --no-deps -r /tmp/ci-tools.txt

WORKDIR /build
COPY spo-kernel/ spo-kernel/

WORKDIR /build/spo-kernel
RUN maturin build --release -m crates/spo-ffi/Cargo.toml --out /wheels

# ── Stage 2: Build Python package ────────────────────────────────
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS python-builder

WORKDIR /build

COPY requirements/build-tools.txt /tmp/build-tools.txt
RUN python -m pip install --no-cache-dir \
    --require-hashes --no-deps -r /tmp/build-tools.txt
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
COPY requirements/server-lock.txt /tmp/server-lock.txt
COPY --from=rust-builder /wheels/*.whl /wheels/

# The project is built into a wheel with the hash-pinned build tools above, so
# the install step consumes only local wheels and no unpinned source tree.
# That step gets its prefix from the environment and runs with --no-index: its
# command line names nothing but local wheel files, and pip cannot contact a
# package index.
RUN python -m pip install --no-cache-dir --prefix=/install \
        --require-hashes --no-deps -r /tmp/server-lock.txt && \
    python -m pip wheel --no-cache-dir --no-deps --no-build-isolation \
        --wheel-dir /wheels . && \
    PIP_PREFIX=/install python -m pip install --no-cache-dir \
        --no-index --no-deps /wheels/*.whl

# ── Stage 3: Production image ────────────────────────────────────
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS production

LABEL maintainer="Miroslav Sotek <protoscience@anulum.li>"
LABEL org.opencontainers.image.source="https://github.com/anulum/scpn-phase-orchestrator"
LABEL org.opencontainers.image.licenses="AGPL-3.0-or-later"

ARG SECURITY_REFRESH_STAMP=manual
RUN echo "security refresh ${SECURITY_REFRESH_STAMP}" >/dev/null && \
    apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 1000 spo && \
    useradd --uid 1000 --gid spo --create-home spo

COPY --from=python-builder /install /usr/local
# The runtime needs no installer. pip vendors msgpack, urllib3 and setuptools
# releases with fixed HIGH advisories, which the release image scan reports.
RUN python -m pip uninstall -y pip
COPY --chown=spo:spo domainpacks/ /app/domainpacks/

WORKDIR /app
USER 1000:1000

# Plain HTTP is deliberate: this is an in-container loopback liveness probe; it
# crosses no trust boundary and carries no credentials or sensitive payload.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4); assert json.load(r)['status']=='healthy'"]

ENTRYPOINT ["python", "-c", "from scpn_phase_orchestrator.runtime.cli import main; main()"]
EXPOSE 8000
CMD ["serve", "domainpacks/minimal_domain/binding_spec.yaml", "--host", "0.0.0.0", "--port", "8000", "--require-kernel"]
