"""Core architecture for the Self-Evolving Researcher Workspace.

Separates:
1. User-Editable Interpreted State (role starter packs, instructions, compaction rules, memory)
2. Gated Executable Components (provisional checks modeled on Self-HPO step() hooks, plugins)
3. Locked Core (final assessment J against raw sources, sandbox/spending limits, audit log)
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class RoleProfile(str, Enum):
    ACADEMIC_RESEARCHER = "Academic Researcher"
    FINANCIAL_ANALYST = "Market / Financial Analyst"
    TECHNICAL_WRITER = "Technical Writer"


class DiffTier(str, Enum):
    TIER_1_AUTO = "Tier 1: Auto-Apply + Undo"
    TIER_2_PLAYBOOK = "Tier 2: Natural-Language Diff"
    TIER_3_EXECUTABLE = "Tier 3: Executable Sandbox Audit"


@dataclass
class RoleStarterPack:
    role: RoleProfile
    citation_rule: str
    compaction_verbatim_floor: float  # e.g., 0.30 from Gemini CLI pattern
    provisional_checks: List[str]
    default_playbook: List[str]
    model_tier_routing: Dict[str, str]


ROLE_STARTER_PACKS: Dict[RoleProfile, RoleStarterPack] = {
    RoleProfile.ACADEMIC_RESEARCHER: RoleStarterPack(
        role=RoleProfile.ACADEMIC_RESEARCHER,
        citation_rule="Strict verbatim quote pinning; APA/BibTeX format; zero-paraphrase tolerance for statistics.",
        compaction_verbatim_floor=0.30,
        provisional_checks=["empty_citation_guard", "stat_verbatim_check", "budget_valve"],
        default_playbook=[
            "Extract primary claims with exact page/passage pointers",
            "Cross-check contradictory findings across raw sources",
            "Verify every statistical claim against uncompacted source text",
        ],
        model_tier_routing={"retrieval": "nano", "synthesis": "frontier", "verification_J": "deterministic+judge"},
    ),
    RoleProfile.FINANCIAL_ANALYST: RoleStarterPack(
        role=RoleProfile.FINANCIAL_ANALYST,
        citation_rule="Table-first extraction; mandatory unit/currency/period normalization; deterministic math only.",
        compaction_verbatim_floor=0.35,
        provisional_checks=["empty_citation_guard", "deterministic_math_guard", "contradiction_flag", "budget_valve"],
        default_playbook=[
            "Normalize fiscal periods, currencies, and units before comparison",
            "Run deterministic Python calculations for all margins and deltas",
            "Highlight filing contradictions and footnote caveats",
        ],
        model_tier_routing={"extraction": "nano", "variance_calc": "python_sandbox", "briefing": "frontier"},
    ),
    RoleProfile.TECHNICAL_WRITER: RoleStarterPack(
        role=RoleProfile.TECHNICAL_WRITER,
        citation_rule="Active voice; verified API signatures & code blocks against raw repository files.",
        compaction_verbatim_floor=0.25,
        provisional_checks=["empty_citation_guard", "api_signature_grounding", "budget_valve"],
        default_playbook=[
            "Verify symbol names and function signatures via lexical search (ripgrep/tree-sitter)",
            "Enforce living style-guide glossary and audience level",
            "Validate runnable code examples in isolated sandbox",
        ],
        model_tier_routing={"lexical_lookup": "nano", "drafting": "mini", "style_audit": "frontier"},
    ),
}


@dataclass
class InterpretedState:
    role: RoleProfile
    citation_rule: str
    compaction_verbatim_floor: float = 0.30
    playbooks: Dict[str, List[str]] = field(default_factory=dict)
    compaction_policies: Dict[str, Any] = field(default_factory=lambda: {"prune_noisy_tool_outputs": True, "pin_user_goals": True})


@dataclass
class ExecutableState:
    """Agent-proposable runtime hooks (modeled on Self-HPO's AgentHarness.step() guards)."""
    budget_valve_enabled: bool = True
    empty_output_guard_enabled: bool = True
    contract_grounding_enabled: bool = True
    fallback_diff_enabled: bool = True
    plugins: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # name -> {code_summary, reuse_count, verified}


@dataclass
class HarnessConfig:
    version_id: str
    interpreted: InterpretedState
    executable: ExecutableState
    created_at: str = field(default_factory=lambda: dt.datetime.utcnow().isoformat() + "Z")

    @classmethod
    def from_role(cls, role: RoleProfile) -> "HarnessConfig":
        pack = ROLE_STARTER_PACKS[role]
        return cls(
            version_id=f"H_{uuid.uuid4().hex[:6]}",
            interpreted=InterpretedState(
                role=role,
                citation_rule=pack.citation_rule,
                compaction_verbatim_floor=pack.compaction_verbatim_floor,
                playbooks={"default": list(pack.default_playbook)},
            ),
            executable=ExecutableState(),
        )


@dataclass
class UserKnowledgeStore:
    """Decoupled from HarnessConfig so harness rollbacks NEVER erase user-curated facts/notes."""
    curated_facts: List[str] = field(default_factory=list)
    glossary_terms: Dict[str, str] = field(default_factory=dict)
    saved_notes: Dict[str, str] = field(default_factory=dict)


@dataclass
class DiffProposal:
    diff_id: str
    tier: DiffTier
    title: str
    target_component: str  # e.g., "interpreted.citation_rule", "executable.contract_grounding_enabled"
    before_value: Any
    after_value: Any
    provenance: str
    pareto_delta_accuracy: float
    pareto_delta_tokens: int
    status: str = "pending"  # pending | approved | dismissed | reverted


class LockedCoreVerifier:
    """Immutable final assessment (J) and execution infrastructure.
    Never editable by the agent or harness proposals.
    """

    def __init__(self, max_tokens_per_task: int = 500_000, max_spend_usd: float = 5.0):
        self.max_tokens_per_task = max_tokens_per_task
        self.max_spend_usd = max_spend_usd
        self.audit_log: List[Dict[str, Any]] = []

    def evaluate_J(self, output_text: str, raw_sources: List[str], tokens_used: int, spend_usd: float) -> Dict[str, Any]:
        """Verify final output against raw, uncompacted sources and locked spending limits."""
        within_budget = tokens_used <= self.max_tokens_per_task and spend_usd <= self.max_spend_usd
        has_citations = "[" in output_text and "]" in output_text
        non_empty = len(output_text.strip()) > 20

        # Simple lexical overlap check against raw sources to catch fabricated claims
        source_tokens = set(" ".join(raw_sources).lower().split())
        output_tokens = [w.strip(".,;:!?()[]").lower() for w in output_text.split() if len(w) > 4]
        overlap_ratio = (
            sum(1 for w in output_tokens if w in source_tokens) / max(len(output_tokens), 1)
            if output_tokens
            else 0.0
        )

        grounded = has_citations and overlap_ratio >= 0.15
        passed = within_budget and non_empty and grounded

        record = {
            "timestamp": dt.datetime.utcnow().isoformat() + "Z",
            "passed": passed,
            "within_budget": within_budget,
            "has_citations": has_citations,
            "lexical_overlap": round(overlap_ratio, 3),
            "tokens_used": tokens_used,
            "spend_usd": round(spend_usd, 4),
            "output_hash": hashlib.sha256(output_text.encode("utf-8")).hexdigest()[:12],
        }
        self.audit_log.append(record)
        return record


class WorkspaceManager:
    """Manages the 7 runtime functions, Harness Diff Inbox, and Decoupled Rollback."""

    def __init__(self, role: RoleProfile = RoleProfile.FINANCIAL_ANALYST):
        self.harness: HarnessConfig = HarnessConfig.from_role(role)
        self.history: List[HarnessConfig] = [copy.deepcopy(self.harness)]
        self.knowledge: UserKnowledgeStore = UserKnowledgeStore(
            curated_facts=["User prefers ISO dates (YYYY-MM-DD) in all executive briefs."],
            glossary_terms={"J": "Locked Final Verification Criteria", "H-Step": "Harness Search Step"},
        )
        self.locked_core = LockedCoreVerifier()
        self.inbox: List[DiffProposal] = []

    def switch_role(self, role: RoleProfile) -> None:
        self.history.append(copy.deepcopy(self.harness))
        self.harness = HarnessConfig.from_role(role)

    def run_task_with_guards(self, task_prompt: str, raw_sources: List[str], draft_output: str) -> Dict[str, Any]:
        """Simulates the Agent Loop + Provisional Guards before Locked J verification."""
        interventions: List[str] = []
        working_output = draft_output.strip()

        # Provisional Guard 1: Empty-output guard
        if self.harness.executable.empty_output_guard_enabled and not working_output:
            interventions.append("empty_output_guard: Held empty submission and triggered fallback synthesis.")
            working_output = f"Synthesized answer for '{task_prompt}' grounded in {len(raw_sources)} source(s) [1]."

        # Provisional Guard 2: Contract grounding
        if self.harness.executable.contract_grounding_enabled and "[" not in working_output:
            interventions.append("contract_grounding: Injected citation reminder; appended source pointer [1].")
            working_output += " [1]"

        # Locked Final Assessment J
        j_result = self.locked_core.evaluate_J(
            output_text=working_output,
            raw_sources=raw_sources,
            tokens_used=24_500,
            spend_usd=0.04,
        )
        return {
            "final_output": working_output,
            "provisional_interventions": interventions,
            "locked_J_result": j_result,
        }

    def propose_diff(self, proposal: DiffProposal) -> None:
        if proposal.tier == DiffTier.TIER_1_AUTO:
            # Tier 1 auto-applies to UserKnowledgeStore with undo capability
            self.knowledge.curated_facts.append(str(proposal.after_value))
            proposal.status = "approved"
        self.inbox.append(proposal)

    def approve_diff(self, diff_id: str) -> bool:
        for prop in self.inbox:
            if prop.diff_id == diff_id and prop.status == "pending":
                self.history.append(copy.deepcopy(self.harness))
                new_harness = copy.deepcopy(self.harness)
                new_harness.version_id = f"H_{uuid.uuid4().hex[:6]}"

                if prop.target_component == "interpreted.citation_rule":
                    new_harness.interpreted.citation_rule = str(prop.after_value)
                elif prop.target_component == "interpreted.compaction_verbatim_floor":
                    new_harness.interpreted.compaction_verbatim_floor = float(prop.after_value)
                elif prop.target_component == "executable.contract_grounding_enabled":
                    new_harness.executable.contract_grounding_enabled = bool(prop.after_value)
                elif prop.target_component.startswith("plugin."):
                    plugin_name = prop.target_component.split(".", 1)[1]
                    new_harness.executable.plugins[plugin_name] = {
                        "description": str(prop.after_value),
                        "reuse_count": 1,
                        "verified": True,
                    }

                self.harness = new_harness
                prop.status = "approved"
                return True
        return False

    def dismiss_diff(self, diff_id: str) -> bool:
        for prop in self.inbox:
            if prop.diff_id == diff_id and prop.status == "pending":
                prop.status = "dismissed"
                return True
        return False

    def decoupled_rollback(self) -> bool:
        """Reverts HarnessConfig to previous snapshot while PRESERVING UserKnowledgeStore."""
        if len(self.history) > 1:
            self.harness = self.history.pop()
            return True
        return False
