"""
Basic usage example for Meta-GEPA optimized instruction proposer.

This example shows how to use the OptimizedInstructionProposer with DSPy's GEPA
optimizer to get better prompt optimization results.
"""

import dspy
from meta_gepa import OptimizedInstructionProposer, create_proposer


# =============================================================================
# EXAMPLE 1: Basic Usage with Default Settings
# =============================================================================

def example_basic_usage():
    """
    Basic example using the optimized proposer with GEPA.
    """
    # Configure your LM
    lm = dspy.LM("openai/gpt-4o-mini")
    dspy.configure(lm=lm)

    # Create the optimized proposer
    proposer = OptimizedInstructionProposer()

    # Define a simple program to optimize
    class SimpleQA(dspy.Module):
        def __init__(self):
            self.generate = dspy.ChainOfThought("question -> answer")

        def forward(self, question):
            return self.generate(question=question)

    # Create your training data
    trainset = [
        dspy.Example(question="What is 2+2?", answer="4").with_inputs("question"),
        dspy.Example(question="What is the capital of France?", answer="Paris").with_inputs("question"),
        # Add more examples...
    ]

    # Define your metric
    def exact_match(example, pred, trace=None):
        return example.answer.lower() == pred.answer.lower()

    # Create and run GEPA with optimized proposer
    optimizer = dspy.GEPA(
        metric=exact_match,
        propose_instructions=proposer,
        num_iterations=3,
    )

    optimized_program = optimizer.compile(SimpleQA(), trainset=trainset)
    return optimized_program


# =============================================================================
# EXAMPLE 2: Using Different Template Variants
# =============================================================================

def example_template_variants():
    """
    Example showing how to use different template variants.
    """
    # Use concise template for faster optimization
    concise_proposer = create_proposer("concise")

    # Use chain-of-thought for complex reasoning tasks
    cot_proposer = create_proposer("chain_of_thought")

    # Use structured template for tasks with many failure modes
    structured_proposer = create_proposer("structured")

    # Use minimal template when token budget is limited
    minimal_proposer = create_proposer("minimal")

    print("Available proposer variants:")
    print("- optimized: Comprehensive analysis (default)")
    print("- concise: Balanced quality/efficiency")
    print("- chain_of_thought: Step-by-step reasoning")
    print("- structured: Table-based failure tracking")
    print("- minimal: Maximum efficiency")


# =============================================================================
# EXAMPLE 3: Custom Configuration
# =============================================================================

def example_custom_configuration():
    """
    Example showing custom proposer configuration.
    """
    # Use a specific LM for reflection (often want a stronger model)
    reflection_lm = dspy.LM("openai/gpt-4o")

    proposer = OptimizedInstructionProposer(
        lm=reflection_lm,
        temperature=0.8,  # Higher for more creative proposals
        max_tokens=4096,  # More tokens for complex instructions
    )

    return proposer


# =============================================================================
# EXAMPLE 4: Math Problem Optimization
# =============================================================================

def example_math_optimization():
    """
    Example optimizing a math problem solver with GEPA.

    This is similar to the AIME benchmark optimization mentioned in GEPA docs.
    """
    lm = dspy.LM("openai/gpt-4o-mini")
    dspy.configure(lm=lm)

    class MathSolver(dspy.Module):
        def __init__(self):
            self.solve = dspy.ChainOfThought(
                "problem -> reasoning, answer"
            )

        def forward(self, problem):
            return self.solve(problem=problem)

    # Sample math problems
    trainset = [
        dspy.Example(
            problem="If x + 5 = 12, what is x?",
            answer="7"
        ).with_inputs("problem"),
        dspy.Example(
            problem="What is 15% of 200?",
            answer="30"
        ).with_inputs("problem"),
        dspy.Example(
            problem="Solve for y: 3y - 9 = 0",
            answer="3"
        ).with_inputs("problem"),
    ]

    def check_answer(example, pred, trace=None):
        try:
            # Normalize answers for comparison
            expected = str(example.answer).strip().lower()
            predicted = str(pred.answer).strip().lower()
            return expected == predicted
        except Exception:
            return False

    # Use optimized proposer
    proposer = OptimizedInstructionProposer()

    optimizer = dspy.GEPA(
        metric=check_answer,
        propose_instructions=proposer,
        num_iterations=5,
    )

    optimized = optimizer.compile(MathSolver(), trainset=trainset)
    return optimized


# =============================================================================
# EXAMPLE 5: Using with Textual Feedback
# =============================================================================

def example_with_feedback():
    """
    Example showing how GEPA's textual feedback improves optimization.

    The optimized proposer is especially effective when textual feedback
    is available, as it structures the analysis of this feedback.
    """
    lm = dspy.LM("openai/gpt-4o-mini")
    dspy.configure(lm=lm)

    class Summarizer(dspy.Module):
        def __init__(self):
            self.summarize = dspy.ChainOfThought("text -> summary")

        def forward(self, text):
            return self.summarize(text=text)

    # Metric that provides textual feedback
    def evaluate_summary(example, pred, trace=None):
        summary = pred.summary

        feedback_parts = []
        score = 1.0

        # Check length
        if len(summary) > len(example.text):
            feedback_parts.append("Summary is longer than original text")
            score -= 0.3

        # Check for key concepts (simplified example)
        if hasattr(example, 'key_concepts'):
            missing = [c for c in example.key_concepts if c.lower() not in summary.lower()]
            if missing:
                feedback_parts.append(f"Missing key concepts: {missing}")
                score -= 0.1 * len(missing)

        if score >= 1.0:
            feedback_parts.append("Good summary that captures main points concisely")

        # Return tuple of (score, feedback) for GEPA
        return (max(0, score), " | ".join(feedback_parts))

    proposer = OptimizedInstructionProposer()

    optimizer = dspy.GEPA(
        metric=evaluate_summary,
        propose_instructions=proposer,
    )

    # The optimized proposer will effectively analyze the textual feedback
    # to generate improved summarization instructions


if __name__ == "__main__":
    print("Meta-GEPA Examples")
    print("=" * 50)
    print()

    print("1. Template Variants Available:")
    example_template_variants()
    print()

    print("Run the other examples after configuring your API keys:")
    print("- example_basic_usage()")
    print("- example_custom_configuration()")
    print("- example_math_optimization()")
    print("- example_with_feedback()")
