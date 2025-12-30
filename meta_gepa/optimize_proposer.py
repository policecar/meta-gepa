"""
Meta-Optimization Runner for GEPA Proposer

This script runs meta-optimization on diverse benchmark data to produce
an optimized proposer template. The template is saved to a file and can
be loaded for future GEPA runs.

Usage:
    python -m meta_gepa.optimize_proposer --output optimized_template.txt

    # Or with more iterations:
    python -m meta_gepa.optimize_proposer --iterations 10 --output my_template.txt
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

# Template cache location
CACHE_DIR = Path(__file__).parent / "cached_templates"
DEFAULT_TEMPLATE_FILE = CACHE_DIR / "optimized_proposer_template.txt"
METADATA_FILE = CACHE_DIR / "template_metadata.json"


def get_default_template_path() -> Path:
    """Get the default path for the cached optimized template."""
    return DEFAULT_TEMPLATE_FILE


def ensure_cache_dir():
    """Ensure the cache directory exists."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def run_meta_optimization_on_benchmarks(
    num_iterations: int = 5,
    benchmarks: list[str] | None = None,
    model: str = "openai/gpt-4o-mini",
    reflection_model: str | None = None,
    verbose: bool = True,
) -> tuple[str, dict[str, Any]]:
    """
    Run meta-optimization using benchmark data.

    Args:
        num_iterations: Number of meta-optimization iterations
        benchmarks: List of benchmark names to use (None = all)
        model: Model to use for task execution
        reflection_model: Model for meta-optimization (defaults to same as model)
        verbose: Print progress

    Returns:
        Tuple of (optimized_template, metadata)
    """
    try:
        import dspy
    except ImportError:
        raise ImportError("DSPy is required. Install with: pip install dspy")

    from .benchmarks import get_all_benchmarks, get_benchmark_by_name
    from .meta_optimizer import MetaGEPA, format_traces_for_proposer

    # Configure LMs
    lm = dspy.LM(model)
    reflection_lm = dspy.LM(reflection_model) if reflection_model else lm
    dspy.configure(lm=lm)

    if verbose:
        print("=" * 60)
        print("Meta-GEPA: Optimizing GEPA's Proposer Template")
        print("=" * 60)
        print(f"Model: {model}")
        print(f"Reflection Model: {reflection_model or model}")
        print(f"Iterations: {num_iterations}")
        print()

    # Get benchmarks
    if benchmarks:
        benchmark_tasks = [get_benchmark_by_name(b) for b in benchmarks]
        benchmark_tasks = [b for b in benchmark_tasks if b is not None]
    else:
        benchmark_tasks = get_all_benchmarks()

    if verbose:
        print(f"Using {len(benchmark_tasks)} benchmarks:")
        for b in benchmark_tasks:
            print(f"  - {b.name} ({b.domain})")
        print()

    # Collect all traces from benchmarks
    all_traces = []
    for benchmark in benchmark_tasks:
        all_traces.extend(benchmark.traces)

    if verbose:
        print(f"Collected {len(all_traces)} execution traces")
        print()

    # Create proposer training examples
    proposer_examples = []
    baseline_instruction = "Complete the task based on the input provided."

    for benchmark in benchmark_tasks:
        # Format traces for this benchmark
        formatted_traces = format_traces_for_proposer(benchmark.traces)

        example = dspy.Example(
            current_instruction=baseline_instruction,
            execution_traces=formatted_traces,
        ).with_inputs("current_instruction", "execution_traces")

        proposer_examples.append(example)

    if verbose:
        print(f"Created {len(proposer_examples)} proposer training examples")
        print()

    # Run meta-optimization using first benchmark's program as representative
    # (The simple metric doesn't need a specific task)
    meta = MetaGEPA(
        task_program=None,  # Use simple heuristic metric
        task_metric=None,
        task_eval_set=[],
        reflection_lm=reflection_lm,
    )

    if verbose:
        print("Running meta-optimization...")
        print("-" * 40)

    optimized_proposer = meta.optimize(
        proposer_trainset=proposer_examples,
        num_iterations=num_iterations,
    )

    # Extract the optimized template
    optimized_template = meta.extract_optimized_template(optimized_proposer)

    if verbose:
        print("-" * 40)
        print("Meta-optimization complete!")
        print()

    # Create metadata
    metadata = {
        "created_at": datetime.now().isoformat(),
        "model": model,
        "reflection_model": reflection_model or model,
        "num_iterations": num_iterations,
        "benchmarks_used": [b.name for b in benchmark_tasks],
        "num_traces": len(all_traces),
        "template_length": len(optimized_template) if optimized_template else 0,
    }

    return optimized_template, metadata


def save_optimized_template(
    template: str,
    metadata: dict[str, Any],
    output_path: Path | str | None = None,
) -> Path:
    """
    Save the optimized template to a file.

    Args:
        template: The optimized template string
        metadata: Metadata about the optimization run
        output_path: Path to save to (defaults to cache location)

    Returns:
        Path where the template was saved
    """
    ensure_cache_dir()

    output_path = Path(output_path) if output_path else DEFAULT_TEMPLATE_FILE

    # Save template
    with open(output_path, "w") as f:
        f.write(template)

    # Save metadata
    metadata_path = output_path.with_suffix(".meta.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return output_path


def load_optimized_template(
    template_path: Path | str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """
    Load a cached optimized template.

    Args:
        template_path: Path to load from (defaults to cache location)

    Returns:
        Tuple of (template_string, metadata_or_none)
    """
    template_path = Path(template_path) if template_path else DEFAULT_TEMPLATE_FILE

    if not template_path.exists():
        raise FileNotFoundError(
            f"No optimized template found at {template_path}. "
            "Run meta-optimization first with: python -m meta_gepa.optimize_proposer"
        )

    with open(template_path) as f:
        template = f.read()

    # Try to load metadata
    metadata = None
    metadata_path = template_path.with_suffix(".meta.json")
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)

    return template, metadata


def get_cached_proposer():
    """
    Get an OptimizedInstructionProposer using the cached template.

    Returns:
        OptimizedInstructionProposer with the cached optimized template

    Raises:
        FileNotFoundError: If no cached template exists
    """
    from .proposer import OptimizedInstructionProposer

    template, metadata = load_optimized_template()

    proposer = OptimizedInstructionProposer(prompt_template=template)

    return proposer, metadata


def has_cached_template() -> bool:
    """Check if a cached optimized template exists."""
    return DEFAULT_TEMPLATE_FILE.exists()


def get_template_age_days() -> float | None:
    """Get the age of the cached template in days, or None if not cached."""
    if not METADATA_FILE.with_suffix("").with_suffix(".meta.json").exists():
        # Check for template-specific metadata
        meta_path = DEFAULT_TEMPLATE_FILE.with_suffix(".meta.json")
        if not meta_path.exists():
            return None

        try:
            with open(meta_path) as f:
                metadata = json.load(f)
            created = datetime.fromisoformat(metadata["created_at"])
            return (datetime.now() - created).days
        except Exception:
            return None

    return None


# =============================================================================
# CLI INTERFACE
# =============================================================================

def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description="Run meta-optimization to create an optimized GEPA proposer template"
    )

    parser.add_argument(
        "--iterations", "-n",
        type=int,
        default=5,
        help="Number of meta-optimization iterations (default: 5)"
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output file path (default: cached in package)"
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default="openai/gpt-4o-mini",
        help="Model for task execution (default: openai/gpt-4o-mini)"
    )

    parser.add_argument(
        "--reflection-model", "-r",
        type=str,
        default=None,
        help="Model for meta-optimization (default: same as --model)"
    )

    parser.add_argument(
        "--benchmarks", "-b",
        type=str,
        nargs="+",
        default=None,
        help="Specific benchmarks to use (default: all)"
    )

    parser.add_argument(
        "--list-benchmarks",
        action="store_true",
        help="List available benchmarks and exit"
    )

    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output"
    )

    parser.add_argument(
        "--show-cached",
        action="store_true",
        help="Show cached template info and exit"
    )

    args = parser.parse_args()

    # Handle info commands
    if args.list_benchmarks:
        from .benchmarks import get_all_benchmarks
        print("Available benchmarks:")
        for b in get_all_benchmarks():
            print(f"  {b.name:25s} - {b.description} ({b.domain})")
        return

    if args.show_cached:
        if has_cached_template():
            template, metadata = load_optimized_template()
            print("Cached template found!")
            print(f"  Path: {DEFAULT_TEMPLATE_FILE}")
            print(f"  Length: {len(template)} chars")
            if metadata:
                print(f"  Created: {metadata.get('created_at', 'unknown')}")
                print(f"  Model: {metadata.get('model', 'unknown')}")
                print(f"  Iterations: {metadata.get('num_iterations', 'unknown')}")
                print(f"  Benchmarks: {', '.join(metadata.get('benchmarks_used', []))}")
            print()
            print("Template preview:")
            print("-" * 40)
            print(template[:500] + "..." if len(template) > 500 else template)
        else:
            print("No cached template found.")
            print("Run meta-optimization with: python -m meta_gepa.optimize_proposer")
        return

    # Run meta-optimization
    print("Starting meta-optimization...")
    print()

    template, metadata = run_meta_optimization_on_benchmarks(
        num_iterations=args.iterations,
        benchmarks=args.benchmarks,
        model=args.model,
        reflection_model=args.reflection_model,
        verbose=not args.quiet,
    )

    if template:
        output_path = save_optimized_template(
            template,
            metadata,
            args.output,
        )

        print()
        print("=" * 60)
        print("SUCCESS! Optimized template saved.")
        print(f"  Path: {output_path}")
        print(f"  Length: {len(template)} chars")
        print()
        print("Usage:")
        print("  from meta_gepa import get_cached_proposer")
        print("  proposer, _ = get_cached_proposer()")
        print("  optimizer = dspy.GEPA(metric=..., propose_instructions=proposer)")
    else:
        print("ERROR: Meta-optimization did not produce a template.")
        print("This may happen if the optimization failed to converge.")
        return 1


if __name__ == "__main__":
    main()
