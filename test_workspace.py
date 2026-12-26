"""Automated verification tests for the Self-Evolving Researcher Workspace."""

import unittest

from harness_core import (
    DiffProposal,
    DiffTier,
    RoleProfile,
    WorkspaceManager,
)
from h_step_optimizer import (
    HarnessCandidate,
    generate_sample_tasks,
    pac_admission_gate,
    run_h_step_cycle,
)
from unit_economics import (
    PricingParams,
    simulate_deliverable_economics,
    simulate_saas_margins,
)


class TestWorkspace(unittest.TestCase):
    def test_provisional_guards_and_locked_j(self):
        ws = WorkspaceManager(role=RoleProfile.FINANCIAL_ANALYST)
        res = ws.run_task_with_guards(
            task_prompt="Check margin",
            raw_sources=["Q4 gross margin reached 66.5% on $7.2M revenue."],
            draft_output="",
        )
        self.assertTrue(len(res["provisional_interventions"]) >= 1)
        self.assertTrue(res["locked_J_result"]["has_citations"])
        self.assertEqual(len(ws.locked_core.audit_log), 1)

    def test_decoupled_rollback_preserves_knowledge(self):
        ws = WorkspaceManager(role=RoleProfile.ACADEMIC_RESEARCHER)
        initial_version = ws.harness.version_id

        # Tier 1 auto-applies to knowledge store
        ws.propose_diff(
            DiffProposal(
                diff_id="t1",
                tier=DiffTier.TIER_1_AUTO,
                title="Fact",
                target_component="knowledge",
                before_value="",
                after_value="Preserved user fact #1",
                provenance="Session 1",
                pareto_delta_accuracy=0.01,
                pareto_delta_tokens=0,
            )
        )
        # Tier 2 mutates harness config
        ws.propose_diff(
            DiffProposal(
                diff_id="t2",
                tier=DiffTier.TIER_2_PLAYBOOK,
                title="Raise floor",
                target_component="interpreted.compaction_verbatim_floor",
                before_value=0.30,
                after_value=0.45,
                provenance="Session 2",
                pareto_delta_accuracy=0.04,
                pareto_delta_tokens=100,
            )
        )
        self.assertTrue(ws.approve_diff("t2"))
        self.assertEqual(ws.harness.interpreted.compaction_verbatim_floor, 0.45)

        # Rollback harness -> floor reverts, knowledge stays intact
        self.assertTrue(ws.decoupled_rollback())
        self.assertEqual(ws.harness.version_id, initial_version)
        self.assertEqual(ws.harness.interpreted.compaction_verbatim_floor, 0.30)
        self.assertIn("Preserved user fact #1", ws.knowledge.curated_facts)

    def test_h_step_and_pac_gate(self):
        search_tasks, fresh_tasks = generate_sample_tasks(n_search=30, n_fresh=40, seed=7)
        seed_h = HarnessCandidate("H_0", "Seed", False, False, False, 0)
        out = run_h_step_cycle(seed_h, search_tasks, fresh_tasks, K=6, eta=0.01)
        self.assertEqual(len(out["candidates"]), 6)
        self.assertGreaterEqual(out["winner"].search_score, out["incumbent_score"])

    def test_unit_economics_margins(self):
        params = PricingParams()
        rows = simulate_deliverable_economics(params, nano_share=0.85)
        self.assertEqual(len(rows), 3)
        self.assertGreater(rows[2]["Gross Margin (%)"], rows[0]["Gross Margin (%)"])
        saas = simulate_saas_margins(params, nano_share=0.85)
        self.assertEqual(len(saas), 6)
        self.assertGreater(saas[-1]["Evolved Nano Margin (%)"], 0.0)


if __name__ == "__main__":
    unittest.main()
