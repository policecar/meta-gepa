"""Tests for the benchmarks module."""

import pytest

from meta_gepa import (
    get_all_benchmarks,
    get_benchmark_by_name,
    collect_all_traces,
    BenchmarkTask,
)
from meta_gepa.benchmarks import (
    create_qa_benchmark,
    create_math_benchmark,
    create_classification_benchmark,
    create_summarization_benchmark,
    create_extraction_benchmark,
    create_code_benchmark,
    create_reasoning_benchmark,
    create_diverse_training_set,
)


class TestBenchmarkStructure:
    """Tests for benchmark data structure."""

    def test_get_all_benchmarks_returns_list(self):
        """Test that get_all_benchmarks returns a list."""
        benchmarks = get_all_benchmarks()
        assert isinstance(benchmarks, list)
        assert len(benchmarks) > 0

    def test_all_benchmarks_have_required_fields(self):
        """Test that all benchmarks have required fields."""
        for benchmark in get_all_benchmarks():
            assert benchmark.name, "Benchmark must have a name"
            assert benchmark.description, "Benchmark must have a description"
            assert benchmark.domain, "Benchmark must have a domain"
            assert benchmark.program_factory, "Benchmark must have a program_factory"
            assert benchmark.examples, "Benchmark must have examples"
            assert benchmark.metric, "Benchmark must have a metric"
            assert benchmark.traces, "Benchmark must have traces"

    def test_get_benchmark_by_name_found(self):
        """Test getting a benchmark by name."""
        benchmark = get_benchmark_by_name("qa_factual")
        assert benchmark is not None
        assert benchmark.name == "qa_factual"

    def test_get_benchmark_by_name_not_found(self):
        """Test getting a non-existent benchmark."""
        benchmark = get_benchmark_by_name("nonexistent_benchmark")
        assert benchmark is None


class TestQABenchmark:
    """Tests for the QA benchmark."""

    def test_qa_benchmark_structure(self):
        """Test QA benchmark has correct structure."""
        benchmark = create_qa_benchmark()
        assert benchmark.name == "qa_factual"
        assert benchmark.domain == "knowledge"
        assert len(benchmark.examples) > 0
        assert len(benchmark.traces) > 0

    def test_qa_examples_have_required_keys(self):
        """Test QA examples have question and answer."""
        benchmark = create_qa_benchmark()
        for example in benchmark.examples:
            assert "question" in example
            assert "answer" in example

    def test_qa_metric_exact_match(self):
        """Test QA metric with exact match."""
        benchmark = create_qa_benchmark()

        class MockPred:
            answer = "Paris"

        example = {"answer": "Paris"}
        score, feedback = benchmark.metric(example, MockPred())
        assert score == 1.0
        assert "Exact match" in feedback


class TestMathBenchmark:
    """Tests for the math benchmark."""

    def test_math_benchmark_structure(self):
        """Test math benchmark has correct structure."""
        benchmark = create_math_benchmark()
        assert benchmark.name == "math_reasoning"
        assert benchmark.domain == "mathematics"

    def test_math_examples_have_required_keys(self):
        """Test math examples have problem and answer."""
        benchmark = create_math_benchmark()
        for example in benchmark.examples:
            assert "problem" in example
            assert "answer" in example

    def test_math_metric_number_extraction(self):
        """Test math metric extracts numbers correctly."""
        benchmark = create_math_benchmark()

        class MockPred:
            answer = "The answer is 30"

        example = {"answer": "30"}
        score, _ = benchmark.metric(example, MockPred())
        assert score == 1.0


class TestClassificationBenchmark:
    """Tests for the classification benchmark."""

    def test_classification_benchmark_structure(self):
        """Test classification benchmark has correct structure."""
        benchmark = create_classification_benchmark()
        assert benchmark.name == "sentiment_classification"
        assert benchmark.domain == "classification"

    def test_classification_metric_correct(self):
        """Test classification metric with correct prediction."""
        benchmark = create_classification_benchmark()

        class MockPred:
            sentiment = "positive"

        example = {"sentiment": "positive"}
        score, _ = benchmark.metric(example, MockPred())
        assert score == 1.0

    def test_classification_metric_incorrect(self):
        """Test classification metric with incorrect prediction."""
        benchmark = create_classification_benchmark()

        class MockPred:
            sentiment = "negative"

        example = {"sentiment": "positive"}
        score, _ = benchmark.metric(example, MockPred())
        assert score == 0.0


class TestSummarizationBenchmark:
    """Tests for the summarization benchmark."""

    def test_summarization_benchmark_structure(self):
        """Test summarization benchmark has correct structure."""
        benchmark = create_summarization_benchmark()
        assert benchmark.name == "summarization"
        assert benchmark.domain == "generation"

    def test_summarization_metric_penalizes_long_summary(self):
        """Test that summaries longer than original are penalized."""
        benchmark = create_summarization_benchmark()

        class MockPred:
            summary = "This is a very long summary that is much longer than the original text would ever be in practice."

        example = {"text": "Short."}
        score, _ = benchmark.metric(example, MockPred())
        assert score == 0.0


class TestTraceCollection:
    """Tests for trace collection utilities."""

    def test_collect_all_traces(self):
        """Test collecting all traces from benchmarks."""
        traces = collect_all_traces()
        assert len(traces) > 0

        # Each trace should have benchmark metadata
        for trace in traces:
            assert "benchmark" in trace
            assert "domain" in trace
            assert "inputs" in trace
            assert "output" in trace
            assert "feedback" in trace

    def test_create_diverse_training_set(self):
        """Test creating diverse training set."""
        training_data = create_diverse_training_set(max_per_benchmark=2)
        assert len(training_data) > 0

        # Check structure
        for item in training_data:
            assert "benchmark" in item
            assert "domain" in item
            assert "example" in item
            assert "traces" in item
            assert "metric" in item


class TestBenchmarkDiversity:
    """Tests for benchmark diversity."""

    def test_multiple_domains_covered(self):
        """Test that benchmarks cover multiple domains."""
        benchmarks = get_all_benchmarks()
        domains = set(b.domain for b in benchmarks)

        assert len(domains) >= 5, "Should cover at least 5 different domains"
        assert "knowledge" in domains
        assert "mathematics" in domains
        assert "classification" in domains

    def test_benchmarks_have_distinct_names(self):
        """Test that all benchmarks have unique names."""
        benchmarks = get_all_benchmarks()
        names = [b.name for b in benchmarks]
        assert len(names) == len(set(names)), "Benchmark names should be unique"
