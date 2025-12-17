"""
Compute Governor v0.1
======================
A universal stopping condition for meaningful computation.

Core principle: Computation should continue only while it produces
measurable information gain. When information gain converges to zero,
further computation is non-productive and should be terminated.

Author: F.G.A. van den Berg
Date: December 2025
License: MIT
"""

import numpy as np
from typing import List, Tuple, Optional
from enum import Enum
from dataclasses import dataclass


class Decision(Enum):
    """Governor decision output."""
    CONTINUE = "CONTINUE"
    STOP = "STOP"


@dataclass
class GovernorState:
    """Tracks the internal state of the governor."""
    step: int
    entropy: float
    delta_entropy: float
    decision: Decision
    converged_steps: int


class ComputeGovernor:
    """
    Compute Governor - Information-theoretic termination control.
    
    Determines when computation should stop based on entropy convergence
    of internal representations. When entropy change (ΔS) approaches zero
    for k consecutive steps, further computation is non-productive.
    
    Usage:
        governor = ComputeGovernor(epsilon=0.01, k=2)
        
        for layer, hidden_state in enumerate(model_layers):
            decision = governor.update(hidden_state)
            if decision == Decision.STOP:
                break  # Further computation is non-productive
    """
    
    def __init__(
        self, 
        epsilon: float = 0.01, 
        k: int = 2,
        min_steps: int = 1,
        temperature: float = 1.0
    ):
        """
        Initialize the Compute Governor.
        
        Args:
            epsilon: Threshold for non-productivity detection. 
                     When |ΔS| < epsilon, step is considered non-productive.
            k: Number of consecutive non-productive steps required to stop.
            min_steps: Minimum steps before stopping is allowed.
            temperature: Temperature for softmax normalization.
        """
        self.epsilon = epsilon
        self.k = k
        self.min_steps = min_steps
        self.temperature = temperature
        self.reset()
    
    def reset(self):
        """Reset governor state for new computation."""
        self.step = 0
        self.prev_entropy = None
        self.converged_steps = 0
        self.history: List[GovernorState] = []
    
    def compute_entropy(self, hidden_state: np.ndarray) -> float:
        """
        Compute Shannon entropy of a hidden state representation.
        
        Args:
            hidden_state: Hidden state vector or matrix.
                          If matrix, entropy is computed on last token.
        
        Returns:
            Shannon entropy in bits.
        """
        # Handle batched/sequence inputs - take last position
        if hidden_state.ndim > 1:
            hidden_state = hidden_state[-1] if hidden_state.ndim == 2 else hidden_state[0, -1]
        
        # Normalize to probability distribution via softmax
        h = hidden_state / self.temperature
        h = h - np.max(h)  # Numerical stability
        exp_h = np.exp(h)
        p = exp_h / np.sum(exp_h)
        
        # Shannon entropy: S = -Σ p_i log2(p_i)
        # Avoid log(0) by filtering zeros
        p = p[p > 0]
        entropy = -np.sum(p * np.log2(p))
        
        return entropy
    
    def update(self, hidden_state: np.ndarray) -> Decision:
        """
        Update governor with new hidden state and return decision.
        
        Args:
            hidden_state: Current hidden state representation.
        
        Returns:
            Decision.CONTINUE if computation should proceed.
            Decision.STOP if computation is non-productive.
        """
        self.step += 1
        
        # Compute current entropy
        entropy = self.compute_entropy(hidden_state)
        
        # Compute entropy change
        if self.prev_entropy is None:
            delta_entropy = entropy  # First step
        else:
            delta_entropy = entropy - self.prev_entropy
        
        # Check for convergence
        if abs(delta_entropy) < self.epsilon:
            self.converged_steps += 1
        else:
            self.converged_steps = 0
        
        # Decision logic
        if self.step < self.min_steps:
            decision = Decision.CONTINUE
        elif self.converged_steps >= self.k:
            decision = Decision.STOP
        else:
            decision = Decision.CONTINUE
        
        # Record state
        state = GovernorState(
            step=self.step,
            entropy=entropy,
            delta_entropy=delta_entropy,
            decision=decision,
            converged_steps=self.converged_steps
        )
        self.history.append(state)
        
        # Update for next iteration
        self.prev_entropy = entropy
        
        return decision
    
    def get_history(self) -> List[GovernorState]:
        """Return history of all states."""
        return self.history
    
    def get_summary(self) -> dict:
        """Return summary statistics."""
        if not self.history:
            return {}
        
        entropies = [s.entropy for s in self.history]
        deltas = [s.delta_entropy for s in self.history]
        
        return {
            "total_steps": len(self.history),
            "exit_step": next((s.step for s in self.history if s.decision == Decision.STOP), None),
            "final_entropy": entropies[-1],
            "entropy_range": (min(entropies), max(entropies)),
            "mean_delta": np.mean(np.abs(deltas)),
            "converged": self.history[-1].decision == Decision.STOP
        }


def evaluate(
    hidden_states: List[np.ndarray],
    epsilon: float = 0.01,
    k: int = 2,
    min_steps: int = 1
) -> Tuple[int, Decision, List[GovernorState]]:
    """
    Convenience function to evaluate a sequence of hidden states.
    
    Args:
        hidden_states: List of hidden state arrays, one per layer/step.
        epsilon: Non-productivity threshold.
        k: Consecutive convergence steps required.
        min_steps: Minimum steps before stopping.
    
    Returns:
        Tuple of (exit_step, final_decision, history)
    """
    governor = ComputeGovernor(epsilon=epsilon, k=k, min_steps=min_steps)
    
    exit_step = len(hidden_states)
    final_decision = Decision.CONTINUE
    
    for i, hidden_state in enumerate(hidden_states):
        decision = governor.update(hidden_state)
        if decision == Decision.STOP:
            exit_step = i + 1
            final_decision = Decision.STOP
            break
    
    return exit_step, final_decision, governor.get_history()


# =============================================================================
# Demo / Self-test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("COMPUTE GOVERNOR v0.1 - Self-test")
    print("=" * 60)
    
    # Simulate hidden states that converge
    np.random.seed(42)
    
    # Create synthetic hidden states: high variance early, low variance late
    hidden_states = []
    for i in range(12):
        # Variance decreases with layer (simulating convergence)
        variance = 1.0 / (1 + i * 0.5)
        h = np.random.randn(768) * variance
        hidden_states.append(h)
    
    print("\nTest 1: Converging hidden states")
    print("-" * 40)
    
    governor = ComputeGovernor(epsilon=0.05, k=2, min_steps=3)
    
    for i, h in enumerate(hidden_states):
        decision = governor.update(h)
        state = governor.history[-1]
        print(f"Layer {i+1:2d}: S={state.entropy:.4f}, ΔS={state.delta_entropy:+.4f}, "
              f"converged={state.converged_steps}, decision={decision.value}")
        if decision == Decision.STOP:
            break
    
    summary = governor.get_summary()
    print(f"\nSummary: Exited at step {summary['exit_step']} of 12")
    print(f"Compute savings: {(12 - summary['exit_step']) / 12 * 100:.1f}%")
    
    # Test 2: Non-converging case
    print("\n" + "=" * 60)
    print("Test 2: Non-converging hidden states")
    print("-" * 40)
    
    hidden_states_noisy = [np.random.randn(768) for _ in range(12)]
    
    exit_step, decision, history = evaluate(
        hidden_states_noisy, 
        epsilon=0.01, 
        k=2, 
        min_steps=3
    )
    
    print(f"Exit step: {exit_step}")
    print(f"Decision: {decision.value}")
    print(f"Converged: {decision == Decision.STOP}")
    
    print("\n" + "=" * 60)
    print("Self-test complete.")
    print("=" * 60)
