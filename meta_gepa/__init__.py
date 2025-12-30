"""
Meta-GEPA: Optimized Prompt Templates for DSPy's GEPA Optimizer

This package provides enhanced instruction proposers for GEPA that leverage
advanced prompt engineering techniques to generate better instructions.

Two approaches are available:
1. Hand-crafted optimized templates (proposer.py)
2. Meta-optimization: Use GEPA to optimize GEPA's own template (meta_optimizer.py)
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

from .meta_optimizer import (
    MetaGEPA,
    run_meta_optimization,
    create_meta_gepa_program,
    format_traces_for_proposer,
    DEFAULT_GEPA_PROPOSER_TEMPLATE,
)

from .optimize_proposer import (
    run_meta_optimization_on_benchmarks,
    save_optimized_template,
    load_optimized_template,
    get_cached_proposer,
    has_cached_template,
)

from .benchmarks import (
    get_all_benchmarks,
    get_benchmark_by_name,
    collect_all_traces,
    BenchmarkTask,
)

__version__ = "0.1.0"
__all__ = [
    # Hand-crafted proposers
    "OptimizedInstructionProposer",
    "create_proposer",
    "get_template_info",
    "compare_templates",
    "OPTIMIZED_PROMPT_TEMPLATE",
    "CONCISE_PROMPT_TEMPLATE",
    "CHAIN_OF_THOUGHT_PROMPT_TEMPLATE",
    "STRUCTURED_REFLECTION_TEMPLATE",
    "MINIMAL_EFFECTIVE_TEMPLATE",
    # Meta-optimization
    "MetaGEPA",
    "run_meta_optimization",
    "create_meta_gepa_program",
    "format_traces_for_proposer",
    "DEFAULT_GEPA_PROPOSER_TEMPLATE",
    # Benchmark runner
    "run_meta_optimization_on_benchmarks",
    "save_optimized_template",
    "load_optimized_template",
    "get_cached_proposer",
    "has_cached_template",
    # Benchmarks
    "get_all_benchmarks",
    "get_benchmark_by_name",
    "collect_all_traces",
    "BenchmarkTask",
]
