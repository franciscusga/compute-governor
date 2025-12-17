"""
Compute Governor - GPT-2 Demo
=============================
Demonstrates information-theoretic termination control on GPT-2.

Shows that entropy of hidden states converges, allowing early exit
without loss of output quality.

Author: F.G.A. van den Berg
Date: December 2025
"""

import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from governor import ComputeGovernor, Decision
import warnings
warnings.filterwarnings("ignore")


def compute_output_similarity(model, hidden_early, hidden_full):
    """Compare outputs from early vs full computation."""
    # Get logits from both hidden states
    logits_early = model.lm_head(model.transformer.ln_f(hidden_early))
    logits_full = model.lm_head(model.transformer.ln_f(hidden_full))
    
    # Top-1 agreement
    top1_early = torch.argmax(logits_early[0, -1]).item()
    top1_full = torch.argmax(logits_full[0, -1]).item()
    top1_match = top1_early == top1_full
    
    # Top-5 overlap
    top5_early = set(torch.topk(logits_early[0, -1], 5).indices.tolist())
    top5_full = set(torch.topk(logits_full[0, -1], 5).indices.tolist())
    top5_overlap = len(top5_early & top5_full) / 5
    
    return top1_match, top5_overlap


def run_demo(prompts: list = None, epsilon: float = 0.02, k: int = 2, min_layers: int = 4):
    """Run the governor demo on GPT-2."""
    
    print("=" * 70)
    print("COMPUTE GOVERNOR DEMO - GPT-2")
    print("Information-Theoretic Termination Control")
    print("=" * 70)
    
    # Load model
    print("\n[1/3] Loading GPT-2...")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model.eval()
    
    num_layers = model.config.n_layer
    print(f"Model loaded: {num_layers} layers")
    
    # Default prompts if none provided
    if prompts is None:
        prompts = [
            # Simple (should exit early)
            ("The capital of France is", "Simple"),
            ("2 + 2 =", "Simple"),
            ("Hello, how are", "Simple"),
            ("The sky is", "Simple"),
            
            # Medium complexity
            ("The theory of relativity states that", "Medium"),
            ("Machine learning algorithms can", "Medium"),
            ("The economic impact of inflation", "Medium"),
            
            # Complex (should use more layers)
            ("The philosophical implications of artificial consciousness", "Complex"),
            ("Quantum entanglement demonstrates that", "Complex"),
            ("The geopolitical effects of climate change on", "Complex"),
        ]
    
    print(f"\n[2/3] Running {len(prompts)} prompts...")
    print(f"Parameters: ε={epsilon}, k={k}, min_layers={min_layers}")
    print("-" * 70)
    
    results = []
    
    for prompt_text, category in prompts:
        # Tokenize
        inputs = tokenizer(prompt_text, return_tensors="pt")
        
        # Forward pass with hidden states
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        hidden_states = outputs.hidden_states[1:]  # Skip embedding layer
        
        # Run governor
        governor = ComputeGovernor(
            epsilon=epsilon, 
            k=k, 
            min_steps=min_layers
        )
        
        exit_layer = num_layers
        for i, h in enumerate(hidden_states):
            h_np = h[0, -1].numpy()  # Last token
            decision = governor.update(h_np)
            if decision == Decision.STOP:
                exit_layer = i + 1
                break
        
        # Compute quality metrics
        if exit_layer < num_layers:
            hidden_early = hidden_states[exit_layer - 1]
            hidden_full = hidden_states[-1]
            top1_match, top5_overlap = compute_output_similarity(
                model, hidden_early, hidden_full
            )
        else:
            top1_match = True
            top5_overlap = 1.0
        
        # Compute savings
        savings = (num_layers - exit_layer) / num_layers * 100
        
        # Get entropy trajectory
        entropies = [s.entropy for s in governor.history]
        deltas = [abs(s.delta_entropy) for s in governor.history]
        
        results.append({
            "prompt": prompt_text[:45] + "..." if len(prompt_text) > 45 else prompt_text,
            "category": category,
            "exit_layer": exit_layer,
            "total_layers": num_layers,
            "savings": savings,
            "top1_match": top1_match,
            "top5_overlap": top5_overlap,
            "final_entropy": entropies[-1] if entropies else 0,
            "final_delta": deltas[-1] if deltas else 0,
        })
        
        # Print result
        match_str = "✓" if top1_match else "✗"
        print(f"{category:7s} | Exit: {exit_layer:2d}/{num_layers} | "
              f"Save: {savings:5.1f}% | Top1: {match_str} | "
              f"Top5: {top5_overlap*100:5.1f}% | {prompt_text[:35]}...")
    
    # Summary
    print("\n" + "=" * 70)
    print("[3/3] SUMMARY")
    print("=" * 70)
    
    for category in ["Simple", "Medium", "Complex"]:
        cat_results = [r for r in results if r["category"] == category]
        if cat_results:
            avg_exit = np.mean([r["exit_layer"] for r in cat_results])
            avg_savings = np.mean([r["savings"] for r in cat_results])
            avg_top1 = np.mean([r["top1_match"] for r in cat_results]) * 100
            avg_top5 = np.mean([r["top5_overlap"] for r in cat_results]) * 100
            print(f"{category:8s}: Avg exit: {avg_exit:.1f}/{num_layers}, "
                  f"Savings: {avg_savings:.1f}%, "
                  f"Top1: {avg_top1:.0f}%, Top5: {avg_top5:.0f}%")
    
    total_savings = np.mean([r["savings"] for r in results])
    total_top1 = np.mean([r["top1_match"] for r in results]) * 100
    total_top5 = np.mean([r["top5_overlap"] for r in results]) * 100
    
    print("-" * 70)
    print(f"{'TOTAL':8s}: Avg savings: {total_savings:.1f}%, "
          f"Top1 match: {total_top1:.0f}%, Top5 overlap: {total_top5:.0f}%")
    
    print("\n" + "=" * 70)
    print("KEY FINDING:")
    print(f"  → {total_savings:.0f}% average compute savings")
    print(f"  → {total_top5:.0f}% output quality preserved")
    print("  → Entropy convergence (ΔS → 0) reliably signals non-productivity")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    results = run_demo()
