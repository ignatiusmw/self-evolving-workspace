"""Self-Evolving Researcher Workspace — Standalone App (AGY PoC).

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import uuid
import pandas as pd
import streamlit as st

from harness_core import (
    ROLE_STARTER_PACKS,
    DiffProposal,
    DiffTier,
    RoleProfile,
    WorkspaceManager,
)
from h_step_optimizer import (
    HarnessCandidate,
    generate_sample_tasks,
    run_h_step_cycle,
)
from unit_economics import (
    PricingParams,
    simulate_deliverable_economics,
    simulate_saas_margins,
)

st.set_page_config(
    page_title="Self-Evolving Researcher Workspace",
    page_icon="🧠",
    layout="wide",
)

# Initialize session state
if "workspace" not in st.session_state:
    ws = WorkspaceManager(role=RoleProfile.FINANCIAL_ANALYST)
    # Seed the Harness Diff Inbox with realistic Tier 1/2/3 proposals
    ws.propose_diff(
        DiffProposal(
            diff_id="diff_t1_01",
            tier=DiffTier.TIER_1_AUTO,
            title="Pin ISO-8601 date preference",
            target_component="knowledge.curated_facts",
            before_value="(none)",
            after_value="Always format fiscal dates as YYYY-MM-DD in variance tables.",
            provenance="Auto-extracted from user edits in Session #4",
            pareto_delta_accuracy=+0.01,
            pareto_delta_tokens=-20,
        )
    )
    ws.propose_diff(
        DiffProposal(
            diff_id="diff_t2_01",
            tier=DiffTier.TIER_2_PLAYBOOK,
            title="Raise compaction verbatim floor to 40% for filings",
            target_component="interpreted.compaction_verbatim_floor",
            before_value=0.35,
            after_value=0.40,
            provenance="Triggered after 2 footnote omissions on SEC 10-K synthesis",
            pareto_delta_accuracy=+0.045,
            pareto_delta_tokens=+180,
        )
    )
    ws.propose_diff(
        DiffProposal(
            diff_id="diff_t3_01",
            tier=DiffTier.TIER_3_EXECUTABLE,
            title="Add deterministic DCF / Margin Variance Plugin",
            target_component="plugin.margin_variance_calc",
            before_value="(manual LLM arithmetic)",
            after_value="Python sandbox plugin: computes YoY margin bps & revenue delta (reused 4x).",
            provenance="Pattern repeated 4 times (> 2-3x reuse threshold); passed J + composed test.",
            pareto_delta_accuracy=+0.072,
            pareto_delta_tokens=-22070,
        )
    )
    st.session_state.workspace = ws

ws: WorkspaceManager = st.session_state.workspace

st.title("Self-Evolving Researcher Workspace")
st.caption(
    f"Active Harness: `{ws.harness.version_id}` | Role: **{ws.harness.interpreted.role.value}** | "
    f"History Snapshots: `{len(ws.history)}` | Locked Core `J`: **Active**"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Role Accelerator & Locked J",
    "2. Harness Diff Inbox & Rollback",
    "3. H-Step Optimizer & V_k Gate",
    "4. Unit Economics & Cash Revenue",
])

# ---------------------------------------------------------------------------
# TAB 1: Role Accelerator & Locked J
# ---------------------------------------------------------------------------
with tab1:
    col_l, col_r = st.columns([1, 2])
    with col_l:
        st.subheader("Day 1 Role Starter Pack")
        selected_role = st.selectbox(
            "Select Operator Role",
            list(RoleProfile),
            index=list(RoleProfile).index(ws.harness.interpreted.role),
            format_func=lambda r: r.value,
        )
        if selected_role != ws.harness.interpreted.role:
            ws.switch_role(selected_role)
            st.rerun()

        pack = ROLE_STARTER_PACKS[ws.harness.interpreted.role]
        st.markdown(f"**Citation Rule:** {ws.harness.interpreted.citation_rule}")
        st.markdown(f"**Compaction Verbatim Floor:** `{ws.harness.interpreted.compaction_verbatim_floor:.0%}`")
        st.markdown("**Model Tier Routing:**")
        st.json(pack.model_tier_routing)

    with col_r:
        st.subheader("Run Task Through Provisional Guards + Locked Core J")
        task_prompt = st.text_input(
            "Research Task",
            value="Compare Q3 vs Q4 gross margin expansion and cite primary filing figures.",
        )
        raw_sources = st.text_area(
            "Raw Uncompacted Sources (used by Locked J)",
            value="Q3 gross margin was 62.0% on $5.0M revenue. Q4 gross margin reached 66.5% on $7.2M revenue (+450 bps).",
            height=80,
        )
        draft_output = st.text_area(
            "Simulated Draft Output (try leaving empty or removing [1] to test Self-HPO guards)",
            value="Gross margin expanded by 450 bps from 62.0% in Q3 to 66.5% in Q4.",
            height=80,
        )
        if st.button("Execute with Provisional Guards & Locked J", type="primary"):
            res = ws.run_task_with_guards(task_prompt, [raw_sources], draft_output)
            if res["provisional_interventions"]:
                for msg in res["provisional_interventions"]:
                    st.warning(f"Provisional Guard Triggered: {msg}")
            else:
                st.info("No provisional guard interventions needed.")

            st.markdown("**Final Output:**")
            st.write(res["final_output"])
            j_res = res["locked_J_result"]
            if j_res["passed"]:
                st.success(f"Locked Core J PASSED (lexical overlap: {j_res['lexical_overlap']}, spend: ${j_res['spend_usd']})")
            else:
                st.error(f"Locked Core J FAILED (overlap: {j_res['lexical_overlap']}, citations: {j_res['has_citations']})")
            st.json(j_res)

# ---------------------------------------------------------------------------
# TAB 2: Harness Diff Inbox & Decoupled Rollback
# ---------------------------------------------------------------------------
with tab2:
    c_inbox, c_state = st.columns([2, 1])
    with c_inbox:
        st.subheader("Harness Diff Inbox (3-Tier Risk Routing)")
        for prop in ws.inbox:
            with st.expander(f"[{prop.status.upper()}] {prop.tier.value} — {prop.title}", expanded=(prop.status == "pending")):
                st.markdown(f"**Target:** `{prop.target_component}`")
                st.markdown(f"**Provenance:** {prop.provenance}")
                st.markdown(f"**Before:** `{prop.before_value}` → **After:** `{prop.after_value}`")
                st.markdown(
                    f"**Pareto Impact:** Accuracy `{prop.pareto_delta_accuracy:+.1%}` | "
                    f"Tokens `{prop.pareto_delta_tokens:+,}`"
                )
                if prop.status == "pending":
                    b1, b2 = st.columns(2)
                    if b1.button("Approve", key=f"app_{prop.diff_id}", type="primary"):
                        ws.approve_diff(prop.diff_id)
                        st.rerun()
                    if b2.button("Dismiss", key=f"dis_{prop.diff_id}"):
                        ws.dismiss_diff(prop.diff_id)
                        st.rerun()

    with c_state:
        st.subheader("Decoupled Rollback")
        st.write(
            "Reverts **HarnessConfig** (playbooks, compaction, plugins) while "
            "**preserving** your `UserKnowledgeStore` facts and notes."
        )
        if st.button("Rollback Harness to T-1", disabled=(len(ws.history) <= 1)):
            ws.decoupled_rollback()
            st.rerun()

        st.markdown("**Preserved User Knowledge:**")
        for fact in ws.knowledge.curated_facts:
            st.markdown(f"- {fact}")
        st.markdown("**Active Plugins:**")
        st.json(ws.harness.executable.plugins)

# ---------------------------------------------------------------------------
# TAB 3: H-Step Optimizer & Fresh Validation Gate V_k
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Fixed-API H-Step Optimizer + Continual PAC-Learning Gate (V_k)")
    col_p1, col_p2, col_p3 = st.columns(3)
    k_cands = col_p1.slider("Candidates per H-Step (K)", 2, 6, 6)
    m_fresh = col_p2.slider("Fresh Validation Tasks (m)", 10, 60, 25)
    eta_val = col_p3.slider("Evaluator Discrepancy Bound (η)", 0.0, 0.05, 0.01, step=0.005)

    if st.button("Run H-Step Search & V_k Admission Gate", type="primary"):
        search_tasks, fresh_tasks = generate_sample_tasks(n_search=30, n_fresh=m_fresh, seed=42)
        seed_harness = HarnessCandidate(
            candidate_id="H_0 (Seed)",
            description="Base seed harness (no guards)",
            budget_valve=False,
            empty_guard=False,
            contract_grounding=False,
            token_overhead=0,
        )
        out = run_h_step_cycle(seed_harness, search_tasks, fresh_tasks, K=k_cands, eta=eta_val)

        m1, m2, m3 = st.columns(3)
        m1.metric("Incumbent H_0 Score", f"{out['incumbent_score']:.1%}")
        m2.metric("Winning Harness", out["winner"].candidate_id, f"{out['winner'].search_score - out['incumbent_score']:+.1%}")
        m3.metric("Next Hard-Task Set |S_{t+1}|", out["next_hard_tasks_count"])

        df_cands = pd.DataFrame([
            {
                "Candidate": c.candidate_id,
                "Description": c.description,
                "Token Overhead": c.token_overhead,
                "Search Score (S_t)": f"{c.search_score:.1%}",
                "Fresh Δ_hat (V_k)": f"{c.fresh_val_delta:+.3f}" if c.fresh_val_delta else "—",
                "PAC Upper Bound": f"{c.pac_upper_bound:+.3f}" if c.pac_upper_bound else "—",
                "Admitted": "✅ Yes" if c.admitted else "❌ No",
                "Gate Reason": c.rejection_reason,
            }
            for c in out["candidates"]
        ])
        st.dataframe(df_cands, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 4: Unit Economics & Cash Revenue
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Model–Harness Tiering & Cash Revenue Simulator")
    s1, s2, s3, s4 = st.columns(4)
    deliv_price = s1.number_input("Deliverable Price ($)", min_value=50, max_value=5000, value=250, step=25)
    saas_price = s2.number_input("SaaS Monthly Tier ($)", min_value=19, max_value=999, value=149, step=10)
    nano_share = s3.slider("Nano-Tier Routing Share (%)", 0, 100, 85, step=5) / 100.0
    hourly_rate = s4.number_input("Operator Audit Rate ($/hr)", min_value=25, max_value=300, value=100, step=25)

    params = PricingParams(
        deliverable_price_usd=float(deliv_price),
        saas_price_usd=float(saas_price),
        human_hourly_rate_usd=float(hourly_rate),
    )

    st.markdown("### Productized Service / Agency Economics (Per Deliverable)")
    df_deliv = pd.DataFrame(simulate_deliverable_economics(params, nano_share=nano_share))
    st.dataframe(df_deliv, use_container_width=True)

    st.markdown("### SaaS Monthly Gross Margin by User Volume")
    df_saas = pd.DataFrame(simulate_saas_margins(params, nano_share=nano_share))
    st.dataframe(df_saas, use_container_width=True)
    st.line_chart(df_saas.set_index("Tasks / Month"))
