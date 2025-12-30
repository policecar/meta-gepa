"""
Benchmark Data Collection for Meta-GEPA

This module provides a collection of diverse benchmark tasks used to
train the meta-optimizer. Each benchmark includes:
- A DSPy program (or program factory)
- Training examples
- An evaluation metric
- Simulated optimization traces

The benchmarks cover multiple domains to ensure the optimized proposer
generalizes well across different types of tasks.
"""

from dataclasses import dataclass, field
from typing import Any, Callable
import random


@dataclass
class BenchmarkTask:
    """A benchmark task for meta-optimization."""
    name: str
    description: str
    domain: str
    program_factory: Callable  # Returns a DSPy Module
    examples: list[dict]
    metric: Callable
    traces: list[dict] = field(default_factory=list)


def create_qa_benchmark() -> BenchmarkTask:
    """Question answering benchmark."""

    def program_factory():
        import dspy
        class QA(dspy.Module):
            def __init__(self):
                self.answer = dspy.ChainOfThought("question -> answer")
            def forward(self, question):
                return self.answer(question=question)
        return QA()

    examples = [
        {"question": "What is the capital of France?", "answer": "Paris"},
        {"question": "Who wrote Hamlet?", "answer": "William Shakespeare"},
        {"question": "What is the largest planet in our solar system?", "answer": "Jupiter"},
        {"question": "In what year did World War II end?", "answer": "1945"},
        {"question": "What is the chemical symbol for gold?", "answer": "Au"},
        {"question": "Who painted the Mona Lisa?", "answer": "Leonardo da Vinci"},
        {"question": "What is the speed of light in meters per second?", "answer": "299,792,458 m/s"},
        {"question": "What is the largest ocean on Earth?", "answer": "Pacific Ocean"},
    ]

    def metric(example, pred, trace=None):
        expected = example["answer"].lower().strip()
        predicted = pred.answer.lower().strip()
        if expected == predicted:
            return (1.0, "Exact match")
        if expected in predicted or predicted in expected:
            return (0.5, f"Partial: expected '{expected}', got '{predicted}'")
        return (0.0, f"Wrong: expected '{expected}', got '{predicted}'")

    # Simulated traces showing common failure patterns
    traces = [
        {
            "inputs": {"question": "What is the atomic number of carbon?"},
            "output": "Carbon has 6 protons",
            "feedback": "Incorrect format. Expected just the number '6', got explanation.",
        },
        {
            "inputs": {"question": "When was the Declaration of Independence signed?"},
            "output": "1776",
            "feedback": "Correct!",
        },
        {
            "inputs": {"question": "What is the capital of Australia?"},
            "output": "Sydney",
            "feedback": "Incorrect. The capital is Canberra, not Sydney (common misconception).",
        },
    ]

    return BenchmarkTask(
        name="qa_factual",
        description="Factual question answering",
        domain="knowledge",
        program_factory=program_factory,
        examples=examples,
        metric=metric,
        traces=traces,
    )


def create_math_benchmark() -> BenchmarkTask:
    """Mathematical reasoning benchmark."""

    def program_factory():
        import dspy
        class MathSolver(dspy.Module):
            def __init__(self):
                self.solve = dspy.ChainOfThought("problem -> reasoning, answer")
            def forward(self, problem):
                return self.solve(problem=problem)
        return MathSolver()

    examples = [
        {"problem": "What is 15% of 200?", "answer": "30"},
        {"problem": "Solve for x: 2x + 5 = 13", "answer": "4"},
        {"problem": "What is the area of a circle with radius 5?", "answer": "78.54"},
        {"problem": "If a train travels at 60 mph for 2.5 hours, how far does it go?", "answer": "150 miles"},
        {"problem": "What is 7! (7 factorial)?", "answer": "5040"},
        {"problem": "Simplify: (3^2 * 3^4) / 3^3", "answer": "27"},
        {"problem": "What is the sum of interior angles in a hexagon?", "answer": "720 degrees"},
        {"problem": "If 3 workers can build a wall in 12 days, how long for 6 workers?", "answer": "6 days"},
    ]

    def metric(example, pred, trace=None):
        import re
        def extract_numbers(s):
            return set(re.findall(r'-?\d+\.?\d*', str(s)))

        expected_nums = extract_numbers(example["answer"])
        predicted_nums = extract_numbers(pred.answer)

        if expected_nums == predicted_nums:
            return (1.0, "Correct answer")
        if expected_nums & predicted_nums:
            return (0.5, f"Partial: expected {expected_nums}, got {predicted_nums}")
        return (0.0, f"Wrong: expected {expected_nums}, got {predicted_nums}")

    traces = [
        {
            "inputs": {"problem": "What is 25% of 80?"},
            "output": "25% of 80 is 20",
            "feedback": "Correct!",
        },
        {
            "inputs": {"problem": "Solve: 3x - 9 = 0"},
            "output": "x = 3",
            "feedback": "Correct!",
        },
        {
            "inputs": {"problem": "What is the square root of 144?"},
            "output": "The square root is approximately 12.1",
            "feedback": "Incorrect. Should be exactly 12, not approximately.",
        },
        {
            "inputs": {"problem": "Calculate compound interest on $1000 at 5% for 2 years"},
            "output": "Interest = 1000 * 0.05 * 2 = $100",
            "feedback": "Wrong formula. Used simple interest instead of compound interest. Should be $102.50.",
        },
    ]

    return BenchmarkTask(
        name="math_reasoning",
        description="Mathematical problem solving",
        domain="mathematics",
        program_factory=program_factory,
        examples=examples,
        metric=metric,
        traces=traces,
    )


def create_classification_benchmark() -> BenchmarkTask:
    """Text classification benchmark."""

    def program_factory():
        import dspy
        class Classifier(dspy.Module):
            def __init__(self):
                self.classify = dspy.ChainOfThought(
                    "text -> sentiment: positive, negative, or neutral"
                )
            def forward(self, text):
                return self.classify(text=text)
        return Classifier()

    examples = [
        {"text": "This product exceeded my expectations!", "sentiment": "positive"},
        {"text": "Terrible experience, would not recommend.", "sentiment": "negative"},
        {"text": "It works as described.", "sentiment": "neutral"},
        {"text": "Best purchase I've ever made!", "sentiment": "positive"},
        {"text": "Complete waste of money.", "sentiment": "negative"},
        {"text": "The item arrived on time.", "sentiment": "neutral"},
        {"text": "I love how easy this is to use!", "sentiment": "positive"},
        {"text": "Poor quality, broke after one week.", "sentiment": "negative"},
    ]

    def metric(example, pred, trace=None):
        expected = example["sentiment"].lower().strip()
        predicted = pred.sentiment.lower().strip()
        if expected == predicted:
            return (1.0, "Correct classification")
        return (0.0, f"Wrong: expected '{expected}', got '{predicted}'")

    traces = [
        {
            "inputs": {"text": "The product is okay, nothing special."},
            "output": "positive",
            "feedback": "Incorrect. 'okay, nothing special' indicates neutral, not positive.",
        },
        {
            "inputs": {"text": "I can't believe how amazing this is!"},
            "output": "positive",
            "feedback": "Correct!",
        },
        {
            "inputs": {"text": "Not bad, but not great either."},
            "output": "negative",
            "feedback": "Incorrect. 'Not bad, but not great' is neutral/mixed, not negative.",
        },
    ]

    return BenchmarkTask(
        name="sentiment_classification",
        description="Sentiment analysis",
        domain="classification",
        program_factory=program_factory,
        examples=examples,
        metric=metric,
        traces=traces,
    )


def create_summarization_benchmark() -> BenchmarkTask:
    """Text summarization benchmark."""

    def program_factory():
        import dspy
        class Summarizer(dspy.Module):
            def __init__(self):
                self.summarize = dspy.ChainOfThought("text -> summary")
            def forward(self, text):
                return self.summarize(text=text)
        return Summarizer()

    examples = [
        {
            "text": "The Amazon rainforest, often referred to as the 'lungs of the Earth', produces about 20% of the world's oxygen. It spans across nine countries in South America, with Brazil containing the largest portion. The forest is home to an estimated 10% of all species on Earth.",
            "summary": "The Amazon rainforest produces 20% of Earth's oxygen, spans nine South American countries (mostly Brazil), and hosts 10% of all species."
        },
        {
            "text": "Python is a high-level programming language known for its readability and versatility. Created by Guido van Rossum in 1991, it has become one of the most popular languages for web development, data science, and artificial intelligence applications.",
            "summary": "Python is a readable, versatile programming language created in 1991, popular for web development, data science, and AI."
        },
        {
            "text": "The Great Wall of China is one of the most impressive architectural feats in history. Construction began in the 7th century BC and continued for centuries. The wall stretches approximately 13,171 miles and was built primarily to protect against invasions from the north.",
            "summary": "The Great Wall of China, built starting in 7th century BC, spans 13,171 miles and was designed to protect against northern invasions."
        },
    ]

    def metric(example, pred, trace=None):
        original_len = len(example["text"])
        summary_len = len(pred.summary)

        feedback_parts = []

        # Check compression ratio
        if summary_len > original_len:
            feedback_parts.append("Summary longer than original")
            return (0.0, " | ".join(feedback_parts))

        compression = summary_len / original_len
        if compression > 0.7:
            feedback_parts.append(f"Insufficient compression ({compression:.1%})")
            score = 0.3
        elif compression > 0.5:
            feedback_parts.append(f"Moderate compression ({compression:.1%})")
            score = 0.6
        else:
            feedback_parts.append(f"Good compression ({compression:.1%})")
            score = 1.0

        return (score, " | ".join(feedback_parts) if feedback_parts else "Good summary")

    traces = [
        {
            "inputs": {"text": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris. It was constructed from 1887 to 1889 as the entrance arch for the 1889 World's Fair."},
            "output": "The Eiffel Tower is a famous landmark in Paris built for the 1889 World's Fair.",
            "feedback": "Good summary - captures key facts with good compression.",
        },
        {
            "inputs": {"text": "Climate change refers to long-term shifts in temperatures and weather patterns."},
            "output": "Climate change refers to long-term shifts in global temperatures and weather patterns, which have been primarily driven by human activities since the industrial revolution, particularly the burning of fossil fuels.",
            "feedback": "Bad - summary is longer than original and adds information not in the source.",
        },
    ]

    return BenchmarkTask(
        name="summarization",
        description="Text summarization",
        domain="generation",
        program_factory=program_factory,
        examples=examples,
        metric=metric,
        traces=traces,
    )


def create_extraction_benchmark() -> BenchmarkTask:
    """Information extraction benchmark."""

    def program_factory():
        import dspy
        class Extractor(dspy.Module):
            def __init__(self):
                self.extract = dspy.ChainOfThought(
                    "text -> entities: list of named entities (people, places, organizations)"
                )
            def forward(self, text):
                return self.extract(text=text)
        return Extractor()

    examples = [
        {
            "text": "Apple Inc. announced that CEO Tim Cook will visit their new headquarters in Cupertino next week.",
            "entities": "Apple Inc., Tim Cook, Cupertino"
        },
        {
            "text": "The United Nations held a meeting in Geneva, where Secretary-General António Guterres addressed climate concerns.",
            "entities": "United Nations, Geneva, António Guterres"
        },
        {
            "text": "Microsoft and Google are competing for dominance in the AI market, with both companies based in the United States.",
            "entities": "Microsoft, Google, United States"
        },
    ]

    def metric(example, pred, trace=None):
        expected = set(e.strip().lower() for e in example["entities"].split(","))
        predicted_str = pred.entities if isinstance(pred.entities, str) else str(pred.entities)
        predicted = set(e.strip().lower() for e in predicted_str.split(","))

        if not predicted:
            return (0.0, "No entities extracted")

        overlap = expected & predicted
        precision = len(overlap) / len(predicted) if predicted else 0
        recall = len(overlap) / len(expected) if expected else 0

        if precision + recall == 0:
            f1 = 0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)

        feedback = f"P={precision:.2f}, R={recall:.2f}, F1={f1:.2f}"
        return (f1, feedback)

    traces = [
        {
            "inputs": {"text": "Barack Obama met with Angela Merkel in Berlin to discuss European relations."},
            "output": "Barack Obama, Angela Merkel, Berlin, European",
            "feedback": "Good extraction but 'European' is not a named entity (it's an adjective).",
        },
        {
            "inputs": {"text": "The CEO announced record profits."},
            "output": "CEO, profits",
            "feedback": "Incorrect - 'CEO' and 'profits' are not named entities without specific names.",
        },
    ]

    return BenchmarkTask(
        name="entity_extraction",
        description="Named entity recognition",
        domain="extraction",
        program_factory=program_factory,
        examples=examples,
        metric=metric,
        traces=traces,
    )


def create_code_benchmark() -> BenchmarkTask:
    """Code generation/explanation benchmark."""

    def program_factory():
        import dspy
        class CodeExplainer(dspy.Module):
            def __init__(self):
                self.explain = dspy.ChainOfThought("code -> explanation")
            def forward(self, code):
                return self.explain(code=code)
        return CodeExplainer()

    examples = [
        {
            "code": "def factorial(n): return 1 if n <= 1 else n * factorial(n-1)",
            "explanation": "Recursive function that calculates factorial of n"
        },
        {
            "code": "[x**2 for x in range(10) if x % 2 == 0]",
            "explanation": "List comprehension that generates squares of even numbers from 0 to 9"
        },
        {
            "code": "lambda x, y: x if x > y else y",
            "explanation": "Lambda function that returns the maximum of two values"
        },
    ]

    def metric(example, pred, trace=None):
        # Check if key concepts are mentioned
        key_terms = {
            "factorial": ["factorial", "recursive", "multiply"],
            "comprehension": ["comprehension", "list", "square", "even"],
            "lambda": ["lambda", "maximum", "max", "larger"],
        }

        explanation = pred.explanation.lower()
        code = example["code"].lower()

        for pattern, terms in key_terms.items():
            if pattern in code:
                found = sum(1 for t in terms if t in explanation)
                score = min(1.0, found / 2)
                feedback = f"Found {found}/{len(terms)} key concepts"
                return (score, feedback)

        return (0.5, "Unable to verify explanation quality")

    traces = [
        {
            "inputs": {"code": "sorted(data, key=lambda x: x[1], reverse=True)"},
            "output": "Sorts the data",
            "feedback": "Too vague. Should mention: sorting by second element, descending order.",
        },
        {
            "inputs": {"code": "sum(1 for x in items if x > 0)"},
            "output": "Counts how many items in the list are greater than zero using a generator expression",
            "feedback": "Excellent - mentions counting, condition, and generator pattern.",
        },
    ]

    return BenchmarkTask(
        name="code_explanation",
        description="Code understanding and explanation",
        domain="code",
        program_factory=program_factory,
        examples=examples,
        metric=metric,
        traces=traces,
    )


def create_reasoning_benchmark() -> BenchmarkTask:
    """Logical reasoning benchmark."""

    def program_factory():
        import dspy
        class Reasoner(dspy.Module):
            def __init__(self):
                self.reason = dspy.ChainOfThought("premises, question -> conclusion")
            def forward(self, premises, question):
                return self.reason(premises=premises, question=question)
        return Reasoner()

    examples = [
        {
            "premises": "All mammals are warm-blooded. Whales are mammals.",
            "question": "Are whales warm-blooded?",
            "conclusion": "Yes, whales are warm-blooded."
        },
        {
            "premises": "If it rains, the ground gets wet. The ground is wet.",
            "question": "Did it rain?",
            "conclusion": "Not necessarily - the ground could be wet for other reasons."
        },
        {
            "premises": "No reptiles have fur. Snakes are reptiles.",
            "question": "Do snakes have fur?",
            "conclusion": "No, snakes do not have fur."
        },
    ]

    def metric(example, pred, trace=None):
        expected = example["conclusion"].lower()
        predicted = pred.conclusion.lower()

        # Check for key agreement words
        expected_positive = any(w in expected for w in ["yes", "true", "correct", "are", "do", "is"])
        expected_negative = any(w in expected for w in ["no", "not", "false", "aren't", "don't"])

        predicted_positive = any(w in predicted for w in ["yes", "true", "correct", "are", "do", "is"])
        predicted_negative = any(w in predicted for w in ["no", "not", "false", "aren't", "don't"])

        # Check if conclusion direction matches
        if expected_positive == predicted_positive and expected_negative == predicted_negative:
            return (1.0, "Correct reasoning direction")
        return (0.0, f"Wrong: expected pattern differs from prediction")

    traces = [
        {
            "inputs": {
                "premises": "All birds can fly. Penguins are birds.",
                "question": "Can penguins fly?"
            },
            "output": "Yes, penguins can fly because all birds can fly.",
            "feedback": "Incorrect! The premise 'All birds can fly' is false. Penguins cannot fly. The model should identify flawed premises.",
        },
        {
            "inputs": {
                "premises": "Some fruits are red. Apples are fruits.",
                "question": "Are all apples red?"
            },
            "output": "No, not all apples are red. 'Some fruits are red' doesn't imply all apples are red.",
            "feedback": "Correct reasoning! Properly identified the logical scope.",
        },
    ]

    return BenchmarkTask(
        name="logical_reasoning",
        description="Logical deduction and reasoning",
        domain="reasoning",
        program_factory=program_factory,
        examples=examples,
        metric=metric,
        traces=traces,
    )


# =============================================================================
# BENCHMARK COLLECTION
# =============================================================================

def get_all_benchmarks() -> list[BenchmarkTask]:
    """Get all available benchmarks."""
    return [
        create_qa_benchmark(),
        create_math_benchmark(),
        create_classification_benchmark(),
        create_summarization_benchmark(),
        create_extraction_benchmark(),
        create_code_benchmark(),
        create_reasoning_benchmark(),
    ]


def get_benchmark_by_name(name: str) -> BenchmarkTask | None:
    """Get a specific benchmark by name."""
    for benchmark in get_all_benchmarks():
        if benchmark.name == name:
            return benchmark
    return None


def get_benchmarks_by_domain(domain: str) -> list[BenchmarkTask]:
    """Get benchmarks filtered by domain."""
    return [b for b in get_all_benchmarks() if b.domain == domain]


def collect_all_traces() -> list[dict]:
    """Collect traces from all benchmarks for meta-optimization."""
    all_traces = []
    for benchmark in get_all_benchmarks():
        for trace in benchmark.traces:
            all_traces.append({
                "benchmark": benchmark.name,
                "domain": benchmark.domain,
                **trace
            })
    return all_traces


def create_diverse_training_set(max_per_benchmark: int = 5) -> list[dict]:
    """
    Create a diverse training set by sampling from all benchmarks.

    Returns a list of examples with their associated traces and metrics.
    """
    training_data = []

    for benchmark in get_all_benchmarks():
        examples = benchmark.examples[:max_per_benchmark]
        traces = benchmark.traces

        for example in examples:
            training_data.append({
                "benchmark": benchmark.name,
                "domain": benchmark.domain,
                "example": example,
                "traces": traces,
                "metric": benchmark.metric,
            })

    return training_data
