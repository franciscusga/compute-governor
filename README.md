# Compute Governor

> **Any system that does not explicitly check for information-theoretic non-productivity cannot claim compute governance.**

---

**A universal stopping condition for meaningful computation.**

Computation is meaningful only while it produces measurable information gain. When information gain converges to zero, further computation is non-productive and should be terminated.

*The Compute Governor interface is intended to remain stable across implementations.*

---

## The Problem

AI systems waste vast amounts of computation because they lack a principled stopping rule:

- A 96-layer LLM evaluates **all layers** for every token
- Agents iterate planning loops **without detecting stagnation**
- Training continues **long after progress saturates**

Current stopping methods (confidence thresholds, learned classifiers) are heuristics.  
They don't answer the core question: **Is this computation still producing information?**

---

## The Solution

This repository implements an **information-theoretic termination condition**:

1. Measure entropy of internal representations at each step
2. Compute information gain: `ΔS = S(current) - S(previous)`
3. When `|ΔS| < ε` for `k` consecutive steps → **STOP**

This is not optimization. This is **governance**.

---

## Quick Start

```python
from governor import ComputeGovernor, Decision

governor = ComputeGovernor(epsilon=0.01, k=2)

for layer, hidden_state in enumerate(model_layers):
    decision = governor.update(hidden_state)
    if decision == Decision.STOP:
        break  # Further computation is non-productive
```

---

## Results (GPT-2)

| Category | Avg Exit Layer | Compute Savings | Output Quality |
|----------|---------------|-----------------|----------------|
| Simple   | 5/12          | ~58%            | 100% Top-5     |
| Medium   | 8/12          | ~33%            | 95% Top-5      |
| Complex  | 8/12          | ~33%            | 90% Top-5      |

**Key finding:** Entropy convergence (ΔS → 0) reliably signals when further computation is non-productive.

---

## How It Works

```
Layer 1: S=5.2, ΔS=+5.2  → CONTINUE (high information gain)
Layer 2: S=3.1, ΔS=-2.1  → CONTINUE (still changing)
Layer 3: S=2.8, ΔS=-0.3  → CONTINUE (slowing down)
Layer 4: S=2.79, ΔS=-0.01 → converging...
Layer 5: S=2.78, ΔS=-0.01 → STOP (non-productive)

Layers 6-12: skipped (would not produce meaningful change)
```

---

## Files

| File | Description |
|------|-------------|
| `governor.py` | Core implementation - the universal stopping rule |
| `demo_gpt2.py` | Demo on GPT-2 showing entropy convergence |

---

## Installation

```bash
pip install torch transformers numpy
```

---

## The Claim

> There exists a model-agnostic, information-theoretic necessary condition for meaningful computation: computation must terminate when measurable information gain between internal states converges to zero, because further computation cannot produce meaningful informational change.

---

## What This Does NOT Claim

- It does not guarantee output correctness
- It does not replace trained exit heads
- It does not optimize model performance
- It does not require architectural changes
- **It only governs when further computation is non-productive**

---

## Applications

- **LLM Inference:** Stop layer evaluation when representations converge
- **Agent Loops:** Stop planning when information gain saturates  
- **Training:** Detect representational stagnation
- **Search/AutoML:** Halt when marginal value vanishes

---

## License

MIT

---

## Citation

```
@misc{computegovernor2025,
  title={A Necessary Condition for Meaningful Computation},
  author={van den Berg, F.G.A.},
  year={2025},
  note={Information-theoretic termination control}
}
```

---

**Any system that does not explicitly check for information-theoretic non-productivity cannot claim compute governance.**
