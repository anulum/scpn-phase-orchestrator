# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — ClusterFuzzLite builder image

FROM gcr.io/oss-fuzz-base/base-builder-python@sha256:6c53ab0a60763cad8ef18ffa800ec052d5418c0321cd7e851ca8e86358bff3b6

COPY . "$SRC/scpn-phase-orchestrator"
COPY .clusterfuzzlite/build.sh "$SRC/build.sh"
WORKDIR "$SRC/scpn-phase-orchestrator"

RUN chmod +x "$SRC/build.sh" && \
    python3 -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version' && \
    python3 -m pip install --no-cache-dir --require-hashes --no-deps -r requirements/runtime-lock-py311.txt && \
    python3 -m pip check
