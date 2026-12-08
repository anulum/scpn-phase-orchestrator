# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator - public accelerator boundary wrapper

"""Production accelerator boundary forwarding module."""

from __future__ import annotations

from ..experimental.accelerators.upde._engine_webgpu import (
    WEBGPU_WORKGROUP_SIZE,
    FloatArray,
    WebGPUBackendCapabilities,
    WebGPUBackendUnavailableError,
    WebGPUKernelPackage,
    build_webgpu_upde_package,
    get_webgpu_backend_capabilities,
    is_webgpu_runtime_available,
    load_webgpu_dispatch_bridge,
    upde_run_webgpu,
)

__all__ = [
    "FloatArray",
    "WEBGPU_WORKGROUP_SIZE",
    "WebGPUBackendUnavailableError",
    "WebGPUBackendCapabilities",
    "WebGPUKernelPackage",
    "get_webgpu_backend_capabilities",
    "is_webgpu_runtime_available",
    "build_webgpu_upde_package",
    "load_webgpu_dispatch_bridge",
    "upde_run_webgpu",
]
