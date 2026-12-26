# Self-Evolving Researcher Workspace (Standalone App)

A standalone Python + Streamlit application implementing the **Self-Evolving Researcher Workspace** architecture, **Fixed-API `H-Step` Optimizer**, **Continual PAC-Learning Validation Gate (`V_k`)**, and **Unit Economics & Cash Revenue Simulator**.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run Automated Tests

```bash
python3 -m unittest test_workspace.py -v
```

## Project Structure

- `app.py` — Streamlit UI with 4 interactive modules (Role Accelerator, Harness Diff Inbox & Rollback, `H-Step` Optimizer, Unit Economics).
- `harness_core.py` — 7-function runtime separation: Interpreted State (Role Starter Packs), Gated Executable Components (`Self-HPO` guards & plugins), Locked Core (`J`), and Decoupled Rollback.
- `h_step_optimizer.py` — Fixed-API `H-Step` candidate search, `SelectHardTasks`, per-group regression budgets, and the `V_k` PAC-learning admission gate.
- `unit_economics.py` — Productized service and SaaS margin simulator with `DSH Everything` plugin reuse savings and model–harness tiering.
- `test_workspace.py` — Unit and integration test suite.
