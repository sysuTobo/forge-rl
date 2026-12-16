"""Compatibility shim for verl 0.10 + TRL 1.20 on this environment.

verl's transformers monkey patch imports AutoModelForCausalLMWithValueHead
from TRL. TRL 1.20 removed it; the class is only used to patch state_dict and
verl does not use value heads for GRPO. Provide an inert alias.
"""

try:
    import torch
    import trl

    if not hasattr(trl, "AutoModelForCausalLMWithValueHead"):
        class AutoModelForCausalLMWithValueHead(torch.nn.Module):
            pass

        trl.AutoModelForCausalLMWithValueHead = AutoModelForCausalLMWithValueHead
except Exception:
    pass
