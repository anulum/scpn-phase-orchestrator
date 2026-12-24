# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Supervisor subsystem

"""Public supervisor facade for policy, topology, hierarchy, and audit helpers.

The supervisor package gathers regime management, event buses, causal and
predictive rollouts, Petri nets, formal exporters, hierarchy transports,
morphogenetic topology diagnostics, value-alignment guards, sheaf/topology
supervisors, and policy-rule engines. Importing the facade exposes types and
functions only; concrete modules own validation, state mutation, export text,
runtime transport boundaries, and any emitted control proposals.
"""

from __future__ import annotations

from scpn_phase_orchestrator.actuation.mapper import ControlAction
from scpn_phase_orchestrator.supervisor.alignment import (
    ValueAlignmentDecision,
    ValueAlignmentGuard,
    ValueAlignmentPolicy,
    ValueConstraint,
    ValueParetoObjective,
    ValueParetoViolation,
    ValueScoreCounterfactual,
    ValueViolation,
    calibrate_value_alignment_replay_evidence,
    value_alignment_policy_from_binding_spec,
    value_alignment_policy_from_template,
)
from scpn_phase_orchestrator.supervisor.byzantine import (
    build_bft_meta_orchestrator_manifest,
    sign_policy_proposal,
)
from scpn_phase_orchestrator.supervisor.causal import (
    CausalGraphEstimate,
    CausalInfluenceEdge,
    CausalInterventionEngine,
    CounterfactualRollout,
    InterventionParameters,
    build_temporal_causal_hypergraph_experiment,
    learn_causal_graph,
)
from scpn_phase_orchestrator.supervisor.cbf_admission import (
    PolicyCBFAdmissionGate,
    PolicyCBFAdmissionRecord,
    PolicyCBFAdmissionResult,
    PolicyCBFChannel,
)
from scpn_phase_orchestrator.supervisor.events import EventBus, RegimeEvent
from scpn_phase_orchestrator.supervisor.evolutionary_examples import (
    EvolutionaryBoundary,
    build_evolutionary_supervisor_search_examples,
    build_evolutionary_supervisor_search_examples_from_worker_a_api,
)
from scpn_phase_orchestrator.supervisor.evolutionary_search import (
    EvolutionaryCandidate,
    EvolutionarySearchConfig,
    EvolutionarySearchReport,
    run_offline_evolutionary_supervisor_search,
)
from scpn_phase_orchestrator.supervisor.federated import (
    FederatedAggregationConfig,
    FederatedNodeUpdate,
    FederatedPolicyAggregationReport,
    build_federated_meta_orchestrator_manifest,
)
from scpn_phase_orchestrator.supervisor.formal_export import (
    FormalCheckerAvailability,
    FormalCheckerCommand,
    FormalCheckerResult,
    FormalRuntimeCertificate,
    FormalSafetyProperty,
    FormalTextArtifact,
    FormalVerificationPackage,
    PrismExport,
    TLAExport,
    audit_formal_checker_availability,
    build_formal_verification_package,
    build_runtime_control_certificate,
    export_petri_net_prism,
    export_petri_net_tla,
    export_policy_rules_prism,
    export_policy_rules_smt,
    export_policy_rules_tla,
    export_stl_specs_prism,
    formal_package_files,
)
from scpn_phase_orchestrator.supervisor.hierarchy import (
    ChildSupervisorSummary,
    HierarchicalOrchestrationPlan,
    HierarchyConsensusRound,
    HierarchyConsensusState,
    HierarchyEscalation,
    HierarchySyncEnvelope,
    HierarchySyncLedger,
    HierarchyTransportRuntime,
    build_hierarchical_orchestration_plan,
    build_hierarchy_sync_envelope,
    ingest_hierarchy_sync_envelopes,
    load_hierarchy_sync_envelope,
    simulate_hierarchy_gossip_consensus,
)
from scpn_phase_orchestrator.supervisor.hierarchy_adapters import (
    HierarchyAdapterResult,
    handle_hierarchy_frame,
    handle_hierarchy_rest_payload,
    replay_hierarchy_jsonl,
)
from scpn_phase_orchestrator.supervisor.information_geometry import (
    InformationGeometryControlProposal,
    InformationGeometryState,
    propose_information_geometry_control,
)
from scpn_phase_orchestrator.supervisor.information_geometry_examples import (
    DistributionPair,
    InformationGeometryScenario,
    build_information_geometry_control_scenarios,
)
from scpn_phase_orchestrator.supervisor.lineage import (
    build_autopoietic_lineage_replay_corpus,
    build_autopoietic_lineage_sandbox,
    build_intergenerational_policy_inheritance,
    build_intergenerational_policy_inheritance_history,
)
from scpn_phase_orchestrator.supervisor.morphogenetic import (
    MorphogeneticFieldPolicy,
    MorphogeneticFieldResult,
    MorphogeneticFieldSnapshot,
    MorphogeneticFieldState,
    MorphogeneticFieldSVG,
    MorphogeneticTopologySupervisor,
    build_morphogenetic_field_snapshot,
    render_morphogenetic_field_svg,
)
from scpn_phase_orchestrator.supervisor.multiverse import (
    MultiverseBranchRecord,
    MultiverseBranchSpec,
    MultiverseCounterfactualManifest,
    simulate_multiverse_counterfactual_branches,
)
from scpn_phase_orchestrator.supervisor.multiverse_examples import (
    BranchCandidate,
    DomainScenario,
    build_multiverse_domain_scenarios,
)
from scpn_phase_orchestrator.supervisor.multiverse_risk import (
    BranchRiskDecision,
    MultiverseRiskReport,
    MultiverseRiskThresholds,
    evaluate_multiverse_branch_risk,
)
from scpn_phase_orchestrator.supervisor.petri_adapter import PetriNetAdapter
from scpn_phase_orchestrator.supervisor.petri_net import (
    Arc,
    Marking,
    PetriNet,
    Place,
    Transition,
)
from scpn_phase_orchestrator.supervisor.policy import SupervisorPolicy
from scpn_phase_orchestrator.supervisor.policy_diagnostics import (
    PolicyDryRunReport,
    PolicyDryRunStep,
    dry_run_policy_rules,
)
from scpn_phase_orchestrator.supervisor.policy_rules import (
    CompoundCondition,
    PolicyAction,
    PolicyCondition,
    PolicyEngine,
    PolicyRule,
    PolicySTLAutomaton,
    PolicySTLResult,
    PolicySTLSpec,
    evaluate_policy_stl_specs,
    load_policy_rules,
    load_policy_stl_specs,
    synthesise_policy_stl_automata,
    synthesize_policy_stl_automata,
)
from scpn_phase_orchestrator.supervisor.predictive import (
    FEPHierarchyAssessment,
    FEPHierarchyChildAssessment,
    FEPPredictionAssessment,
    FEPPredictiveSupervisor,
    Prediction,
    PredictiveSupervisor,
    assess_fep_hierarchy,
)
from scpn_phase_orchestrator.supervisor.regimes import Regime, RegimeManager
from scpn_phase_orchestrator.supervisor.rust_backend import (
    SUPERVISOR_RUST_SYMBOLS,
    RustSupervisorBackendStatus,
    audit_rust_supervisor_backend,
)
from scpn_phase_orchestrator.supervisor.sheaf import (
    SheafCoherenceResult,
    SheafCoherenceSupervisor,
    SheafControlProposal,
    SheafObstructionSummary,
    build_sheaf_obstruction_summary,
    propose_sheaf_obstruction_control,
    sheaf_coherence,
    sheaf_laplacian,
)
from scpn_phase_orchestrator.supervisor.strange_loop import (
    StrangeLoopAssessment,
    StrangeLoopDriftScenario,
    StrangeLoopDriftScenarioResult,
    StrangeLoopSupervisor,
    build_strange_loop_drift_scenarios,
    evaluate_strange_loop_drift_scenarios,
)
from scpn_phase_orchestrator.supervisor.topology import (
    HigherOrderTopologySupervisor,
    TopologyMutationPolicy,
    TopologyMutationResult,
)
from scpn_phase_orchestrator.supervisor.topos_policy import (
    PolicyCompositionMorphism,
    PolicyCompositionObject,
    PolicyCompositionObligation,
    PolicyCompositionValidationReport,
    validate_policy_composition_category,
)

__all__ = [
    "Arc",
    "BranchCandidate",
    "BranchRiskDecision",
    "CausalInterventionEngine",
    "CausalGraphEstimate",
    "CausalInfluenceEdge",
    "ChildSupervisorSummary",
    "CompoundCondition",
    "ControlAction",
    "CounterfactualRollout",
    "DistributionPair",
    "EventBus",
    "DomainScenario",
    "EvolutionaryBoundary",
    "EvolutionaryCandidate",
    "EvolutionarySearchConfig",
    "EvolutionarySearchReport",
    "FederatedAggregationConfig",
    "FederatedNodeUpdate",
    "FederatedPolicyAggregationReport",
    "FEPHierarchyAssessment",
    "FEPHierarchyChildAssessment",
    "FEPPredictionAssessment",
    "FEPPredictiveSupervisor",
    "FormalCheckerAvailability",
    "FormalCheckerCommand",
    "FormalCheckerResult",
    "FormalRuntimeCertificate",
    "FormalSafetyProperty",
    "FormalTextArtifact",
    "FormalVerificationPackage",
    "HierarchicalOrchestrationPlan",
    "HierarchyAdapterResult",
    "HierarchyConsensusRound",
    "HierarchyConsensusState",
    "HierarchyEscalation",
    "HierarchySyncEnvelope",
    "HierarchySyncLedger",
    "HierarchyTransportRuntime",
    "HigherOrderTopologySupervisor",
    "InformationGeometryControlProposal",
    "InformationGeometryScenario",
    "InformationGeometryState",
    "InterventionParameters",
    "Marking",
    "MorphogeneticFieldPolicy",
    "MorphogeneticFieldResult",
    "MorphogeneticFieldSnapshot",
    "MorphogeneticFieldSVG",
    "MorphogeneticFieldState",
    "MorphogeneticTopologySupervisor",
    "MultiverseBranchRecord",
    "MultiverseBranchSpec",
    "MultiverseCounterfactualManifest",
    "MultiverseRiskReport",
    "MultiverseRiskThresholds",
    "PetriNet",
    "PetriNetAdapter",
    "Place",
    "PolicyAction",
    "PolicyCBFAdmissionGate",
    "PolicyCBFAdmissionRecord",
    "PolicyCBFAdmissionResult",
    "PolicyCBFChannel",
    "PolicyCompositionMorphism",
    "PolicyCompositionObject",
    "PolicyCompositionObligation",
    "PolicyCompositionValidationReport",
    "PolicyDryRunReport",
    "PolicyDryRunStep",
    "PolicyCondition",
    "PolicyEngine",
    "PolicyRule",
    "PolicySTLAutomaton",
    "PolicySTLResult",
    "PolicySTLSpec",
    "PrismExport",
    "Prediction",
    "PredictiveSupervisor",
    "Regime",
    "RegimeEvent",
    "RegimeManager",
    "RustSupervisorBackendStatus",
    "SUPERVISOR_RUST_SYMBOLS",
    "SheafCoherenceResult",
    "SheafCoherenceSupervisor",
    "SheafControlProposal",
    "SheafObstructionSummary",
    "StrangeLoopAssessment",
    "StrangeLoopDriftScenario",
    "StrangeLoopDriftScenarioResult",
    "StrangeLoopSupervisor",
    "SupervisorPolicy",
    "Transition",
    "TopologyMutationPolicy",
    "TopologyMutationResult",
    "TLAExport",
    "ValueAlignmentDecision",
    "ValueAlignmentGuard",
    "ValueAlignmentPolicy",
    "ValueParetoObjective",
    "ValueParetoViolation",
    "ValueScoreCounterfactual",
    "ValueConstraint",
    "ValueViolation",
    "calibrate_value_alignment_replay_evidence",
    "assess_fep_hierarchy",
    "audit_formal_checker_availability",
    "audit_rust_supervisor_backend",
    "build_bft_meta_orchestrator_manifest",
    "build_autopoietic_lineage_replay_corpus",
    "build_autopoietic_lineage_sandbox",
    "build_intergenerational_policy_inheritance_history",
    "build_evolutionary_supervisor_search_examples",
    "build_evolutionary_supervisor_search_examples_from_worker_a_api",
    "build_federated_meta_orchestrator_manifest",
    "build_formal_verification_package",
    "build_hierarchical_orchestration_plan",
    "build_hierarchy_sync_envelope",
    "build_information_geometry_control_scenarios",
    "build_intergenerational_policy_inheritance",
    "build_morphogenetic_field_snapshot",
    "build_multiverse_domain_scenarios",
    "build_runtime_control_certificate",
    "build_strange_loop_drift_scenarios",
    "build_sheaf_obstruction_summary",
    "build_temporal_causal_hypergraph_experiment",
    "render_morphogenetic_field_svg",
    "dry_run_policy_rules",
    "export_petri_net_prism",
    "export_petri_net_tla",
    "export_policy_rules_prism",
    "export_policy_rules_smt",
    "export_policy_rules_tla",
    "export_stl_specs_prism",
    "formal_package_files",
    "evaluate_policy_stl_specs",
    "evaluate_strange_loop_drift_scenarios",
    "evaluate_multiverse_branch_risk",
    "handle_hierarchy_frame",
    "handle_hierarchy_rest_payload",
    "load_policy_rules",
    "load_policy_stl_specs",
    "ingest_hierarchy_sync_envelopes",
    "load_hierarchy_sync_envelope",
    "learn_causal_graph",
    "propose_information_geometry_control",
    "propose_sheaf_obstruction_control",
    "sheaf_coherence",
    "sheaf_laplacian",
    "replay_hierarchy_jsonl",
    "run_offline_evolutionary_supervisor_search",
    "simulate_multiverse_counterfactual_branches",
    "simulate_hierarchy_gossip_consensus",
    "sign_policy_proposal",
    "synthesise_policy_stl_automata",
    "synthesize_policy_stl_automata",
    "validate_policy_composition_category",
    "value_alignment_policy_from_binding_spec",
    "value_alignment_policy_from_template",
]
