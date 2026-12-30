# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — hardware evidence with real files for Studio tests

"""Write the files of a complete hardware evidence bundle and describe them."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

ARTIFACT = "build/hardware/minimal_domain/fpga_top.v"
REPORT = "reports/minimal_domain_parity.json"


def write_hardware_evidence(root: Path) -> dict[str, object]:
    """Write both evidence files below ``root`` and return the complete evidence."""
    contents = {
        ARTIFACT: b"module fpga_top; endmodule\n",
        REPORT: b'{"passed": true}\n',
    }
    for name, content in contents.items():
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
    return {
        "generated_artifact_path": ARTIFACT,
        "generated_artifact_sha256": sha256(contents[ARTIFACT]).hexdigest(),
        "simulator_parity_report": REPORT,
        "simulator_parity_sha256": sha256(contents[REPORT]).hexdigest(),
        "simulator_parity_status": "passed",
        "target_toolchain": "yosys-nextpnr",
        "target_toolchain_version": "yosys 0.40 / nextpnr 0.7",
        "operator_signoff": True,
    }
