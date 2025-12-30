"""
Meta-GEPA: Using GEPA to Optimize GEPA's Proposer Prompt Template

This module implements a meta-optimization approach where GEPA is used to
optimize its own instruction proposer template. The key insight is that
the proposer template is itself a prompt that can be optimized.

The optimization works as follows:
1. Define the proposer as a DSPy module with a signature
2. Create training data from real optimization scenarios
3. Define a metric that evaluates proposer quality by measuring
   whether proposed instructions actually improve downstream performance
4. Run GEPA to optimize the proposer template

This is a nested optimization:
- Outer loop: GEPA optimizes the proposer template
- Inner evaluation: For each template candidate, measure if it produces
  instructions that improve the target task
"""

from typing import Any, Callable, Sequence
from dataclasses import dataclass, field


# Default proposer template (the one we're trying to improve)
DEFAULT_GEPA_PROPOSER_TEMPLATE = '''I provided an assistant with the following instructions to perform a task for me:
```
{curr_instructions}
```

The following are examples of different task inputs provided to the assistant along with the assistant's response for each of them, and some feedback on how the assistant's response could be better:
```
{inputs_outputs_feedback}
```

Your task is to write a new instruction for the assistant.

Read the inputs carefully and identify the input format and infer detailed task description about the task I wish to solve with the assistant.

Read all the assistant responses and the corresponding feedback. Identify all niche and domain specific factual information about the task and include it in the instruction, as a lot of it may not be available to the assistant in the future. The assistant may have utilized a generalizable strategy to solve the task, if so, include that in the instruction as well.

Provide the new instructions within ``` blocks.
'''


@dataclass
class ProposerExample:
    """
    A training example for the meta-optimization.

    Represents a scenario where we have:
    - A current instruction being used
    - Execution traces with inputs, outputs, and feedback
    - The target task's evaluation metric
    - (Optionally) A known good instruction for comparison

    Attributes:
        current_instruction: The instruction being optimized
        traces: List of (input, output, feedback) tuples
        task_metric: Function to evaluate task outputs
        task_inputs: Inputs for evaluating proposed instructions
        reference_instruction: Optional known-good instruction
    """
    current_instruction: str
    traces: list[dict[str, Any]]
    task_metric: Callable | None = None
    task_inputs: list[dict[str, Any]] = field(default_factory=list)
    reference_instruction: str | None = None


class InstructionProposerSignature:
    """
    DSPy-style signature for the instruction proposer.

    Input:
        current_instruction: The current instruction being optimized
        execution_traces: Formatted traces with inputs, outputs, feedback

    Output:
        proposed_instruction: A new, improved instruction
    """
    pass


def create_meta_gepa_program():
    """
    Create a DSPy program that represents the instruction proposer.

    This program takes execution traces and proposes improved instructions.
    GEPA will optimize the prompt/instruction for this program.

    Returns:
        A DSPy Module that can be optimized with GEPA.
    """
    try:
        import dspy
    except ImportError:
        raise ImportError("DSPy is required. Install with: pip install dspy")

    class InstructionProposer(dspy.Module):
        """
        A DSPy module that proposes improved instructions based on execution traces.

        This is the module that GEPA will optimize. The signature describes
        what the proposer should do, and GEPA will optimize the instructions
        for how to do it well.
        """

        def __init__(self):
            super().__init__()
            self.propose = dspy.ChainOfThought(
                "current_instruction, execution_traces -> proposed_instruction"
            )

        def forward(self, current_instruction: str, execution_traces: str) -> str:
            result = self.propose(
                current_instruction=current_instruction,
                execution_traces=execution_traces,
            )
            return result

    return InstructionProposer()


def format_traces_for_proposer(traces: list[dict[str, Any]]) -> str:
    """
    Format execution traces into the structure expected by the proposer.

    Args:
        traces: List of dicts with 'inputs', 'output', 'feedback' keys

    Returns:
        Formatted string representation of traces
    """
    parts = []
    for i, trace in enumerate(traces, 1):
        inputs = trace.get("inputs", trace.get("Inputs", {}))
        output = trace.get("output", trace.get("Generated_Outputs", ""))
        feedback = trace.get("feedback", trace.get("Feedback", ""))

        parts.append(f"### Example {i}")
        parts.append("")
        parts.append("**Inputs:**")
        if isinstance(inputs, dict):
            for key, value in inputs.items():
                # Truncate very long values
                value_str = str(value)
                if len(value_str) > 500:
                    value_str = value_str[:500] + "..."
                parts.append(f"- {key}: {value_str}")
        else:
            parts.append(str(inputs))
        parts.append("")
        parts.append("**Output:**")
        output_str = str(output)
        if len(output_str) > 1000:
            output_str = output_str[:1000] + "..."
        parts.append(output_str)
        parts.append("")
        parts.append("**Feedback:**")
        parts.append(str(feedback))
        parts.append("")
        parts.append("---")
        parts.append("")

    return "\n".join(parts)


def create_proposer_metric(
    task_program,
    task_metric: Callable,
    task_eval_set: list,
    num_eval_samples: int = 5,
):
    """
    Create a metric that evaluates proposer quality.

    The metric works by:
    1. Taking the proposed instruction
    2. Applying it to the task program
    3. Running the program on evaluation examples
    4. Measuring improvement over the current instruction

    Args:
        task_program: The DSPy program being optimized (cloneable)
        task_metric: Metric function for the target task
        task_eval_set: Evaluation examples for the target task
        num_eval_samples: Number of samples to evaluate on

    Returns:
        A metric function compatible with GEPA
    """
    import random

    def proposer_metric(example, pred, trace=None):
        """
        Evaluate if the proposed instruction improves the task.

        Args:
            example: ProposerExample with current_instruction and traces
            pred: Prediction with proposed_instruction

        Returns:
            Tuple of (score, feedback) or just score
        """
        proposed = pred.proposed_instruction
        current = example.current_instruction

        # Sample evaluation examples
        eval_samples = random.sample(
            task_eval_set,
            min(num_eval_samples, len(task_eval_set))
        )

        # Evaluate with current instruction
        current_scores = []
        for eval_ex in eval_samples:
            try:
                # Clone program and set instruction
                prog = task_program.deepcopy()
                # Apply current instruction (implementation depends on program structure)
                _apply_instruction(prog, current)
                result = prog(**eval_ex.inputs())
                score = task_metric(eval_ex, result)
                current_scores.append(float(score) if isinstance(score, (int, float, bool)) else score[0])
            except Exception:
                current_scores.append(0.0)

        # Evaluate with proposed instruction
        proposed_scores = []
        for eval_ex in eval_samples:
            try:
                prog = task_program.deepcopy()
                _apply_instruction(prog, proposed)
                result = prog(**eval_ex.inputs())
                score = task_metric(eval_ex, result)
                proposed_scores.append(float(score) if isinstance(score, (int, float, bool)) else score[0])
            except Exception:
                proposed_scores.append(0.0)

        # Calculate improvement
        current_avg = sum(current_scores) / len(current_scores) if current_scores else 0
        proposed_avg = sum(proposed_scores) / len(proposed_scores) if proposed_scores else 0

        improvement = proposed_avg - current_avg

        # Generate feedback
        feedback_parts = []
        if improvement > 0:
            feedback_parts.append(f"Improvement of {improvement:.3f} ({current_avg:.3f} → {proposed_avg:.3f})")
        elif improvement < 0:
            feedback_parts.append(f"Regression of {-improvement:.3f} ({current_avg:.3f} → {proposed_avg:.3f})")
        else:
            feedback_parts.append(f"No change ({current_avg:.3f})")

        # Score: reward improvement, penalize regression
        # Normalize to [0, 1] range with 0.5 as baseline (no change)
        score = 0.5 + (improvement / 2)  # Assumes scores in [0, 1]
        score = max(0.0, min(1.0, score))

        return (score, " | ".join(feedback_parts))

    return proposer_metric


def _apply_instruction(program, instruction: str):
    """
    Apply an instruction to a DSPy program.

    This modifies the program's predictor(s) to use the given instruction.
    """
    # Find predictors and update their instructions
    for name, module in program.named_predictors():
        if hasattr(module, 'signature'):
            # Update the signature's instructions field
            module.signature = module.signature.with_instructions(instruction)


class MetaGEPA:
    """
    Meta-optimizer that uses GEPA to optimize GEPA's proposer template.

    This class orchestrates the meta-optimization by:
    1. Creating a proposer program that can be optimized
    2. Building training data from optimization scenarios
    3. Running GEPA to find the best proposer template

    Example:
        ```python
        meta = MetaGEPA(
            task_program=my_qa_program,
            task_metric=exact_match,
            task_trainset=train_examples,
        )

        optimized_proposer = meta.optimize(
            proposer_trainset=proposer_examples,
            num_iterations=5,
        )
        ```
    """

    def __init__(
        self,
        task_program=None,
        task_metric: Callable = None,
        task_eval_set: list = None,
        reflection_lm=None,
    ):
        """
        Initialize the meta-optimizer.

        Args:
            task_program: The DSPy program for the target task
            task_metric: Evaluation metric for the target task
            task_eval_set: Evaluation examples for the target task
            reflection_lm: LM to use for the proposer (defaults to settings.lm)
        """
        self.task_program = task_program
        self.task_metric = task_metric
        self.task_eval_set = task_eval_set or []
        self.reflection_lm = reflection_lm

    def create_proposer_trainset(
        self,
        optimization_logs: list[dict] = None,
    ) -> list:
        """
        Create training examples for the proposer from optimization logs.

        Args:
            optimization_logs: List of dicts with 'instruction', 'traces' keys

        Returns:
            List of DSPy Examples for training the proposer
        """
        try:
            import dspy
        except ImportError:
            raise ImportError("DSPy is required")

        examples = []

        if optimization_logs:
            for log in optimization_logs:
                ex = dspy.Example(
                    current_instruction=log.get("instruction", ""),
                    execution_traces=format_traces_for_proposer(log.get("traces", [])),
                ).with_inputs("current_instruction", "execution_traces")
                examples.append(ex)

        return examples

    def optimize(
        self,
        proposer_trainset: list = None,
        num_iterations: int = 5,
        minibatch_size: int = 4,
        **gepa_kwargs,
    ):
        """
        Run meta-optimization to find the best proposer template.

        Args:
            proposer_trainset: Training examples for the proposer
            num_iterations: Number of GEPA iterations
            minibatch_size: Size of minibatches for evaluation
            **gepa_kwargs: Additional arguments for GEPA

        Returns:
            Optimized proposer program
        """
        try:
            import dspy
        except ImportError:
            raise ImportError("DSPy is required")

        if self.reflection_lm:
            dspy.configure(lm=self.reflection_lm)

        # Create the proposer program
        proposer = create_meta_gepa_program()

        # Create the metric
        if self.task_program and self.task_metric and self.task_eval_set:
            metric = create_proposer_metric(
                self.task_program,
                self.task_metric,
                self.task_eval_set,
            )
        else:
            # Fallback: use a simple metric based on instruction quality heuristics
            metric = self._simple_proposer_metric

        # Run GEPA
        optimizer = dspy.GEPA(
            metric=metric,
            num_iterations=num_iterations,
            minibatch_size=minibatch_size,
            **gepa_kwargs,
        )

        optimized = optimizer.compile(
            proposer,
            trainset=proposer_trainset or [],
        )

        return optimized

    @staticmethod
    def _simple_proposer_metric(example, pred, trace=None):
        """
        Simple heuristic metric for instruction quality.

        Evaluates basic quality signals without running the target task.
        """
        instruction = pred.proposed_instruction

        score = 0.5  # Baseline
        feedback_parts = []

        # Check for minimum length
        if len(instruction) < 50:
            score -= 0.2
            feedback_parts.append("Too short (< 50 chars)")
        elif len(instruction) > 100:
            score += 0.1
            feedback_parts.append("Good length")

        # Check for specificity markers
        specific_markers = ["must", "should", "always", "never", "ensure", "format"]
        found_markers = [m for m in specific_markers if m.lower() in instruction.lower()]
        if found_markers:
            score += 0.05 * len(found_markers)
            feedback_parts.append(f"Has {len(found_markers)} specificity markers")

        # Check for structure
        if any(c in instruction for c in ["1.", "2.", "-", "•", "*"]):
            score += 0.1
            feedback_parts.append("Has structure/formatting")

        # Penalize vagueness
        vague_phrases = ["try to", "be careful", "make sure", "do your best"]
        found_vague = [p for p in vague_phrases if p.lower() in instruction.lower()]
        if found_vague:
            score -= 0.05 * len(found_vague)
            feedback_parts.append(f"Has {len(found_vague)} vague phrases")

        score = max(0.0, min(1.0, score))
        return (score, " | ".join(feedback_parts) if feedback_parts else "OK")

    def extract_optimized_template(self, optimized_proposer) -> str:
        """
        Extract the optimized template from the proposer program.

        Args:
            optimized_proposer: The optimized DSPy proposer program

        Returns:
            The optimized prompt template string
        """
        # Get the instruction from the optimized program
        for name, predictor in optimized_proposer.named_predictors():
            if hasattr(predictor, 'signature'):
                sig = predictor.signature
                if hasattr(sig, 'instructions'):
                    return sig.instructions

        return None


def run_meta_optimization(
    task_program,
    task_metric: Callable,
    task_trainset: list,
    task_evalset: list = None,
    num_meta_iterations: int = 5,
    reflection_lm=None,
    verbose: bool = True,
):
    """
    Convenience function to run meta-optimization end-to-end.

    This function:
    1. Runs initial GEPA on the task to collect optimization traces
    2. Uses those traces as training data for meta-optimization
    3. Optimizes the proposer template
    4. Returns the optimized template

    Args:
        task_program: DSPy program for the target task
        task_metric: Evaluation metric for the task
        task_trainset: Training examples for the task
        task_evalset: Evaluation examples (defaults to trainset)
        num_meta_iterations: Number of meta-optimization iterations
        reflection_lm: LM for the proposer
        verbose: Whether to print progress

    Returns:
        Tuple of (optimized_template, optimization_history)
    """
    try:
        import dspy
    except ImportError:
        raise ImportError("DSPy is required")

    task_evalset = task_evalset or task_trainset

    if verbose:
        print("Step 1: Running initial GEPA to collect traces...")

    # Run initial GEPA to collect optimization traces
    initial_optimizer = dspy.GEPA(
        metric=task_metric,
        num_iterations=2,  # Just enough to get traces
    )

    # Note: In practice, you'd capture the traces from this run
    # For now, we'll create synthetic training data

    if verbose:
        print("Step 2: Creating proposer training data...")

    # Create meta-optimizer
    meta = MetaGEPA(
        task_program=task_program,
        task_metric=task_metric,
        task_eval_set=task_evalset,
        reflection_lm=reflection_lm,
    )

    # Create training examples from the task trainset
    # Each example shows: current (baseline) instruction + traces → propose better
    proposer_examples = []
    baseline_instruction = "Complete the task based on the input."

    for i, ex in enumerate(task_trainset[:10]):  # Use subset for training
        # Simulate traces by running the program
        try:
            result = task_program(**ex.inputs())
            score = task_metric(ex, result)

            trace = {
                "inputs": ex.inputs(),
                "output": str(result),
                "feedback": f"Score: {score}" if isinstance(score, (int, float)) else str(score),
            }

            proposer_ex = dspy.Example(
                current_instruction=baseline_instruction,
                execution_traces=format_traces_for_proposer([trace]),
            ).with_inputs("current_instruction", "execution_traces")

            proposer_examples.append(proposer_ex)
        except Exception as e:
            if verbose:
                print(f"  Warning: Failed to create example {i}: {e}")

    if verbose:
        print(f"  Created {len(proposer_examples)} proposer training examples")
        print("Step 3: Running meta-optimization...")

    # Run meta-optimization
    optimized_proposer = meta.optimize(
        proposer_trainset=proposer_examples,
        num_iterations=num_meta_iterations,
    )

    # Extract the optimized template
    optimized_template = meta.extract_optimized_template(optimized_proposer)

    if verbose:
        print("Done!")
        if optimized_template:
            print(f"\nOptimized template ({len(optimized_template)} chars):")
            print("-" * 50)
            print(optimized_template[:500] + "..." if len(optimized_template) > 500 else optimized_template)

    return optimized_template, {"proposer": optimized_proposer}
