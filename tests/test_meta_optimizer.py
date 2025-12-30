"""Tests for the meta-optimization module."""

import pytest

from meta_gepa import (
    MetaGEPA,
    format_traces_for_proposer,
    DEFAULT_GEPA_PROPOSER_TEMPLATE,
)
from meta_gepa.meta_optimizer import ProposerExample


class TestDefaultTemplate:
    """Tests for the default GEPA template."""

    def test_template_has_required_placeholders(self):
        """Verify the default template has required placeholders."""
        assert "{curr_instructions}" in DEFAULT_GEPA_PROPOSER_TEMPLATE
        assert "{inputs_outputs_feedback}" in DEFAULT_GEPA_PROPOSER_TEMPLATE

    def test_template_matches_known_structure(self):
        """Verify template contains expected content."""
        template = DEFAULT_GEPA_PROPOSER_TEMPLATE
        assert "I provided an assistant" in template
        assert "write a new instruction" in template
        assert "``` blocks" in template


class TestFormatTracesForProposer:
    """Tests for trace formatting."""

    def test_format_empty_traces(self):
        """Test formatting empty trace list."""
        result = format_traces_for_proposer([])
        assert result == ""

    def test_format_single_trace(self):
        """Test formatting a single trace."""
        traces = [
            {
                "inputs": {"question": "What is 2+2?"},
                "output": "4",
                "feedback": "Correct!",
            }
        ]
        result = format_traces_for_proposer(traces)
        assert "Example 1" in result
        assert "question" in result
        assert "2+2" in result
        assert "4" in result
        assert "Correct!" in result

    def test_format_multiple_traces(self):
        """Test formatting multiple traces."""
        traces = [
            {"inputs": {"x": "a"}, "output": "out1", "feedback": "Good"},
            {"inputs": {"x": "b"}, "output": "out2", "feedback": "Bad"},
        ]
        result = format_traces_for_proposer(traces)
        assert "Example 1" in result
        assert "Example 2" in result
        assert "out1" in result
        assert "out2" in result

    def test_format_traces_with_capitalized_keys(self):
        """Test formatting traces with capitalized keys (GEPA format)."""
        traces = [
            {
                "Inputs": {"q": "test"},
                "Generated_Outputs": "answer",
                "Feedback": "feedback text",
            }
        ]
        result = format_traces_for_proposer(traces)
        assert "test" in result
        assert "answer" in result
        assert "feedback text" in result

    def test_format_traces_truncates_long_values(self):
        """Test that very long values are truncated."""
        long_value = "x" * 1000
        traces = [
            {"inputs": {"long": long_value}, "output": "out", "feedback": "fb"}
        ]
        result = format_traces_for_proposer(traces)
        # Should be truncated with ...
        assert "..." in result

    def test_format_traces_with_dict_inputs(self):
        """Test formatting traces with dict inputs."""
        traces = [
            {
                "inputs": {"key1": "val1", "key2": "val2"},
                "output": "result",
                "feedback": "ok",
            }
        ]
        result = format_traces_for_proposer(traces)
        assert "key1" in result
        assert "val1" in result
        assert "key2" in result
        assert "val2" in result


class TestMetaGEPA:
    """Tests for the MetaGEPA class."""

    def test_init_defaults(self):
        """Test default initialization."""
        meta = MetaGEPA()
        assert meta.task_program is None
        assert meta.task_metric is None
        assert meta.task_eval_set == []
        assert meta.reflection_lm is None

    def test_init_with_params(self):
        """Test initialization with parameters."""
        def dummy_metric(ex, pred):
            return 1.0

        meta = MetaGEPA(
            task_program="dummy",
            task_metric=dummy_metric,
            task_eval_set=[1, 2, 3],
        )
        assert meta.task_program == "dummy"
        assert meta.task_metric == dummy_metric
        assert meta.task_eval_set == [1, 2, 3]

    def test_simple_proposer_metric_short_instruction(self):
        """Test simple metric penalizes short instructions."""

        class MockPred:
            proposed_instruction = "Hi"

        class MockExample:
            current_instruction = "Test"

        score, feedback = MetaGEPA._simple_proposer_metric(MockExample(), MockPred())
        assert score < 0.5  # Should be penalized
        assert "Too short" in feedback

    def test_simple_proposer_metric_good_instruction(self):
        """Test simple metric rewards good instructions."""

        class MockPred:
            proposed_instruction = """
            You must follow these steps:
            1. First, analyze the input carefully
            2. Then, apply the relevant rules
            3. Always validate your output
            4. Never skip important steps
            """

        class MockExample:
            current_instruction = "Test"

        score, feedback = MetaGEPA._simple_proposer_metric(MockExample(), MockPred())
        assert score > 0.5  # Should be rewarded
        assert "specificity markers" in feedback.lower() or "structure" in feedback.lower()

    def test_simple_proposer_metric_vague_instruction(self):
        """Test simple metric penalizes vague instructions."""

        class MockPred:
            proposed_instruction = "Try to do your best and be careful to make sure things work properly."

        class MockExample:
            current_instruction = "Test"

        score, feedback = MetaGEPA._simple_proposer_metric(MockExample(), MockPred())
        assert "vague" in feedback.lower()


class TestProposerExample:
    """Tests for ProposerExample dataclass."""

    def test_create_minimal(self):
        """Test creating minimal example."""
        ex = ProposerExample(
            current_instruction="Do the task",
            traces=[],
        )
        assert ex.current_instruction == "Do the task"
        assert ex.traces == []
        assert ex.task_metric is None
        assert ex.task_inputs == []
        assert ex.reference_instruction is None

    def test_create_full(self):
        """Test creating full example."""
        def metric(a, b):
            return 1.0

        ex = ProposerExample(
            current_instruction="Do the task",
            traces=[{"x": 1}],
            task_metric=metric,
            task_inputs=[{"input": "test"}],
            reference_instruction="Better instruction",
        )
        assert ex.current_instruction == "Do the task"
        assert len(ex.traces) == 1
        assert ex.task_metric is not None
        assert len(ex.task_inputs) == 1
        assert ex.reference_instruction == "Better instruction"


class TestIntegration:
    """Integration tests (require dspy, skipped if not available)."""

    @pytest.fixture
    def check_dspy(self):
        """Check if dspy is available."""
        try:
            import dspy
            return True
        except ImportError:
            pytest.skip("DSPy not available")

    def test_create_proposer_trainset_empty(self, check_dspy):
        """Test creating empty trainset."""
        meta = MetaGEPA()
        result = meta.create_proposer_trainset(optimization_logs=[])
        assert result == []

    def test_create_proposer_trainset_with_logs(self, check_dspy):
        """Test creating trainset from logs."""
        meta = MetaGEPA()
        logs = [
            {
                "instruction": "Do the task",
                "traces": [
                    {"inputs": {"x": 1}, "output": "y", "feedback": "good"}
                ],
            }
        ]
        result = meta.create_proposer_trainset(optimization_logs=logs)
        assert len(result) == 1
