"""
Meta-GEPA: Optimized Prompt Templates for DSPy's GEPA Optimizer

This package provides enhanced instruction proposers for GEPA that leverage
advanced prompt engineering techniques to generate better instructions.
"""

from .proposer import (
    OptimizedInstructionProposer,
    create_proposer,
    get_template_info,
    compare_templates,
    OPTIMIZED_PROMPT_TEMPLATE,
    CONCISE_PROMPT_TEMPLATE,
    CHAIN_OF_THOUGHT_PROMPT_TEMPLATE,
    STRUCTURED_REFLECTION_TEMPLATE,
    MINIMAL_EFFECTIVE_TEMPLATE,
)

__version__ = "0.1.0"
__all__ = [
    "OptimizedInstructionProposer",
    "create_proposer",
    "get_template_info",
    "compare_templates",
    "OPTIMIZED_PROMPT_TEMPLATE",
    "CONCISE_PROMPT_TEMPLATE",
    "CHAIN_OF_THOUGHT_PROMPT_TEMPLATE",
    "STRUCTURED_REFLECTION_TEMPLATE",
    "MINIMAL_EFFECTIVE_TEMPLATE",
]
