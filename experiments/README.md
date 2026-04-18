# AgentOS Experiments

Research experiments for studying and mitigating objective drift in long-horizon multi-agent tasks.

## Structure

```
experiments/
├── policy/                  # Context policy (MLP) for drift mitigation
│   ├── trajectory_collector.py   # Collects agent trajectories into SQLite
│   ├── context_policy.py         # 2-layer MLP policy (train / predict / save / load)
│   └── trainer.py                # Thin coordinator: load → train → save
├── drift/
│   └── drift_experiment.py       # Full 4-phase experiment orchestrator
└── test_pipeline.py              # Smoke test: planning → execution pipeline
```

## Running the drift experiment

```bash
# Full run (collect 5 baselines, train, run 5 guided)
python experiments/drift/drift_experiment.py

# Quick smoke test
python experiments/drift/drift_experiment.py --turns 10 --collect-runs 2 --guided-runs 2 --epochs 20

# Skip collection and reuse a saved policy
python experiments/drift/drift_experiment.py --skip-collect --skip-train --model-path models/context_policy.pt
```

## How it works

1. **Phase 1 — Collect**: Run the agent on a benchmark task with no policy. Record `(state_embedding, context_config, violated)` triples in SQLite.
2. **Phase 2 — Train**: Fit a 2-layer MLP (behavioral cloning) on the collected trajectories.
3. **Phase 3 — Guided**: Re-run the agent; the policy predicts `constraint_weight` each turn and injects a constraint reminder into the LLM prompt when `constraint_weight > 0.5`.
4. **Phase 4 — Results**: Print a drift-score comparison table (baseline vs. policy-guided).
