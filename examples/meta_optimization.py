"""
Meta-Optimization Example: Using GEPA to Optimize GEPA's Proposer

This example demonstrates how to use GEPA to optimize its own instruction
proposer template. The key insight is that the proposer is itself a prompt
that can be optimized.

The optimization works by:
1. Treating the proposer as a DSPy module
2. Defining a metric that measures if proposed instructions improve the task
3. Running GEPA on the proposer module
"""

import dspy
from meta_gepa import (
    MetaGEPA,
    run_meta_optimization,
    DEFAULT_GEPA_PROPOSER_TEMPLATE,
)


# =============================================================================
# EXAMPLE 1: Full Meta-Optimization Pipeline
# =============================================================================

def example_full_meta_optimization():
    """
    Complete example of meta-optimizing GEPA's proposer.

    This runs the full pipeline:
    1. Define a target task (QA in this case)
    2. Run meta-optimization to find the best proposer template
    3. Use the optimized template in subsequent GEPA runs
    """
    # Configure LM
    lm = dspy.LM("openai/gpt-4o-mini")
    dspy.configure(lm=lm)

    # Define the target task: Question Answering
    class SimpleQA(dspy.Module):
        def __init__(self):
            self.answer = dspy.ChainOfThought("question -> answer")

        def forward(self, question):
            return self.answer(question=question)

    # Training data for the QA task
    qa_trainset = [
        dspy.Example(
            question="What is the capital of France?",
            answer="Paris"
        ).with_inputs("question"),
        dspy.Example(
            question="Who wrote Romeo and Juliet?",
            answer="William Shakespeare"
        ).with_inputs("question"),
        dspy.Example(
            question="What is 15 * 23?",
            answer="345"
        ).with_inputs("question"),
        dspy.Example(
            question="What planet is known as the Red Planet?",
            answer="Mars"
        ).with_inputs("question"),
        dspy.Example(
            question="In what year did World War II end?",
            answer="1945"
        ).with_inputs("question"),
    ]

    # Metric for the QA task
    def qa_metric(example, pred, trace=None):
        expected = example.answer.lower().strip()
        predicted = pred.answer.lower().strip()

        # Exact match
        if expected == predicted:
            return (1.0, "Exact match")

        # Contains match
        if expected in predicted or predicted in expected:
            return (0.7, f"Partial match: expected '{expected}', got '{predicted}'")

        return (0.0, f"No match: expected '{expected}', got '{predicted}'")

    # Run meta-optimization
    print("Running meta-optimization...")
    print("=" * 60)

    optimized_template, history = run_meta_optimization(
        task_program=SimpleQA(),
        task_metric=qa_metric,
        task_trainset=qa_trainset,
        num_meta_iterations=3,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("Meta-optimization complete!")

    if optimized_template:
        print(f"\nOptimized proposer template:")
        print("-" * 40)
        print(optimized_template)

    return optimized_template


# =============================================================================
# EXAMPLE 2: Custom Meta-Optimization with More Control
# =============================================================================

def example_custom_meta_optimization():
    """
    Example with more control over the meta-optimization process.

    This shows how to:
    - Create custom training data for the proposer
    - Configure the MetaGEPA class directly
    - Extract and use the optimized template
    """
    lm = dspy.LM("openai/gpt-4o-mini")
    dspy.configure(lm=lm)

    # Define a math task
    class MathSolver(dspy.Module):
        def __init__(self):
            self.solve = dspy.ChainOfThought("problem -> solution, answer")

        def forward(self, problem):
            return self.solve(problem=problem)

    # Math training set
    math_trainset = [
        dspy.Example(
            problem="If a train travels at 60 mph for 2.5 hours, how far does it go?",
            answer="150 miles"
        ).with_inputs("problem"),
        dspy.Example(
            problem="What is 25% of 80?",
            answer="20"
        ).with_inputs("problem"),
        dspy.Example(
            problem="Solve: 3x + 7 = 22",
            answer="x = 5"
        ).with_inputs("problem"),
    ]

    def math_metric(example, pred, trace=None):
        # Extract numbers from answers for comparison
        import re

        def extract_numbers(s):
            return set(re.findall(r'-?\d+\.?\d*', str(s)))

        expected_nums = extract_numbers(example.answer)
        predicted_nums = extract_numbers(pred.answer)

        if expected_nums == predicted_nums:
            return 1.0
        elif expected_nums & predicted_nums:  # Some overlap
            return 0.5
        return 0.0

    # Create meta-optimizer with custom settings
    meta = MetaGEPA(
        task_program=MathSolver(),
        task_metric=math_metric,
        task_eval_set=math_trainset,
    )

    # Create training examples for the proposer
    # These simulate scenarios where we have execution traces
    proposer_trainset = meta.create_proposer_trainset(
        optimization_logs=[
            {
                "instruction": "Solve the math problem step by step.",
                "traces": [
                    {
                        "inputs": {"problem": "What is 5 + 7?"},
                        "output": "12",
                        "feedback": "Correct!",
                    },
                    {
                        "inputs": {"problem": "What is 15% of 200?"},
                        "output": "20",
                        "feedback": "Incorrect. The answer is 30.",
                    },
                ],
            },
        ]
    )

    print("Running custom meta-optimization...")

    # Run optimization
    optimized_proposer = meta.optimize(
        proposer_trainset=proposer_trainset,
        num_iterations=3,
    )

    # Extract the template
    template = meta.extract_optimized_template(optimized_proposer)

    print(f"\nExtracted template: {template[:200] if template else 'None'}...")

    return template


# =============================================================================
# EXAMPLE 3: Compare Default vs Meta-Optimized Proposer
# =============================================================================

def example_compare_proposers():
    """
    Compare the performance of default vs meta-optimized proposer.

    This example:
    1. Runs GEPA with the default proposer
    2. Runs meta-optimization to get an optimized proposer
    3. Runs GEPA again with the optimized proposer
    4. Compares the results
    """
    from meta_gepa import OptimizedInstructionProposer

    lm = dspy.LM("openai/gpt-4o-mini")
    dspy.configure(lm=lm)

    class TextClassifier(dspy.Module):
        def __init__(self):
            self.classify = dspy.ChainOfThought(
                "text -> sentiment: positive, negative, or neutral"
            )

        def forward(self, text):
            return self.classify(text=text)

    trainset = [
        dspy.Example(text="I love this product!", sentiment="positive").with_inputs("text"),
        dspy.Example(text="This is terrible.", sentiment="negative").with_inputs("text"),
        dspy.Example(text="It's okay I guess.", sentiment="neutral").with_inputs("text"),
        dspy.Example(text="Best purchase ever!", sentiment="positive").with_inputs("text"),
        dspy.Example(text="Waste of money.", sentiment="negative").with_inputs("text"),
    ]

    def sentiment_metric(example, pred, trace=None):
        return example.sentiment.lower() == pred.sentiment.lower()

    print("Step 1: Running GEPA with default proposer...")
    optimizer1 = dspy.GEPA(
        metric=sentiment_metric,
        num_iterations=2,
    )
    result1 = optimizer1.compile(TextClassifier(), trainset=trainset)

    print("\nStep 2: Running GEPA with hand-crafted optimized proposer...")
    optimized_proposer = OptimizedInstructionProposer()
    optimizer2 = dspy.GEPA(
        metric=sentiment_metric,
        propose_instructions=optimized_proposer,
        num_iterations=2,
    )
    result2 = optimizer2.compile(TextClassifier(), trainset=trainset)

    print("\nStep 3: Running meta-optimization...")
    optimized_template, _ = run_meta_optimization(
        task_program=TextClassifier(),
        task_metric=sentiment_metric,
        task_trainset=trainset,
        num_meta_iterations=2,
        verbose=False,
    )

    if optimized_template:
        print("\nStep 4: Running GEPA with meta-optimized proposer...")
        meta_proposer = OptimizedInstructionProposer(prompt_template=optimized_template)
        optimizer3 = dspy.GEPA(
            metric=sentiment_metric,
            propose_instructions=meta_proposer,
            num_iterations=2,
        )
        result3 = optimizer3.compile(TextClassifier(), trainset=trainset)

    print("\nComparison complete!")
    print("(In practice, you'd evaluate each result on a held-out test set)")


# =============================================================================
# EXAMPLE 4: Iterative Meta-Optimization
# =============================================================================

def example_iterative_meta_optimization():
    """
    Run multiple rounds of meta-optimization, each time using the
    previously optimized template as the starting point.

    This demonstrates how you can iteratively improve the proposer.
    """
    from meta_gepa import OptimizedInstructionProposer

    lm = dspy.LM("openai/gpt-4o-mini")
    dspy.configure(lm=lm)

    class Summarizer(dspy.Module):
        def __init__(self):
            self.summarize = dspy.ChainOfThought("text -> summary")

        def forward(self, text):
            return self.summarize(text=text)

    trainset = [
        dspy.Example(
            text="The quick brown fox jumps over the lazy dog. This sentence contains every letter of the alphabet.",
            summary="A pangram sentence featuring a fox and dog."
        ).with_inputs("text"),
        dspy.Example(
            text="Python is a high-level programming language known for its readability and versatility. It was created by Guido van Rossum.",
            summary="Python is a readable, versatile programming language created by Guido van Rossum."
        ).with_inputs("text"),
    ]

    def summary_metric(example, pred, trace=None):
        # Simple length ratio check
        original_len = len(example.text)
        summary_len = len(pred.summary)

        if summary_len > original_len:
            return 0.0  # Summary shouldn't be longer

        # Reward compression while maintaining some content
        compression = summary_len / original_len
        if 0.2 <= compression <= 0.5:
            return 1.0
        elif 0.1 <= compression <= 0.7:
            return 0.5
        return 0.2

    current_template = DEFAULT_GEPA_PROPOSER_TEMPLATE
    templates = [("initial", current_template)]

    print("Running iterative meta-optimization...")
    for round_num in range(3):
        print(f"\n--- Round {round_num + 1} ---")

        # Run meta-optimization with current template as baseline
        optimized_template, _ = run_meta_optimization(
            task_program=Summarizer(),
            task_metric=summary_metric,
            task_trainset=trainset,
            num_meta_iterations=2,
            verbose=False,
        )

        if optimized_template:
            current_template = optimized_template
            templates.append((f"round_{round_num + 1}", optimized_template))
            print(f"  Template length: {len(optimized_template)} chars")

    print("\n" + "=" * 60)
    print(f"Collected {len(templates)} template versions")
    for name, template in templates:
        print(f"  {name}: {len(template)} chars")

    return templates


if __name__ == "__main__":
    print("Meta-GEPA Examples")
    print("=" * 60)
    print()
    print("Available examples:")
    print("1. example_full_meta_optimization() - Complete pipeline")
    print("2. example_custom_meta_optimization() - Fine-grained control")
    print("3. example_compare_proposers() - Compare default vs optimized")
    print("4. example_iterative_meta_optimization() - Multiple rounds")
    print()
    print("Run examples after configuring your API keys.")
    print()
    print("Quick start:")
    print("  from examples.meta_optimization import example_full_meta_optimization")
    print("  optimized_template = example_full_meta_optimization()")
