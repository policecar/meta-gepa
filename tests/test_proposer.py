"""Tests for the optimized instruction proposer."""

import pytest

from meta_gepa import (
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


class TestTemplates:
    """Tests for template constants."""

    def test_optimized_template_has_required_placeholders(self):
        """Verify optimized template has required format placeholders."""
        assert "{curr_instructions}" in OPTIMIZED_PROMPT_TEMPLATE
        assert "{inputs_outputs_feedback}" in OPTIMIZED_PROMPT_TEMPLATE

    def test_concise_template_has_required_placeholders(self):
        """Verify concise template has required format placeholders."""
        assert "{curr_instructions}" in CONCISE_PROMPT_TEMPLATE
        assert "{inputs_outputs_feedback}" in CONCISE_PROMPT_TEMPLATE

    def test_cot_template_has_required_placeholders(self):
        """Verify chain-of-thought template has required format placeholders."""
        assert "{curr_instructions}" in CHAIN_OF_THOUGHT_PROMPT_TEMPLATE
        assert "{inputs_outputs_feedback}" in CHAIN_OF_THOUGHT_PROMPT_TEMPLATE

    def test_structured_template_has_required_placeholders(self):
        """Verify structured template has required format placeholders."""
        assert "{curr_instructions}" in STRUCTURED_REFLECTION_TEMPLATE
        assert "{inputs_outputs_feedback}" in STRUCTURED_REFLECTION_TEMPLATE

    def test_minimal_template_has_required_placeholders(self):
        """Verify minimal template has required format placeholders."""
        assert "{curr_instructions}" in MINIMAL_EFFECTIVE_TEMPLATE
        assert "{inputs_outputs_feedback}" in MINIMAL_EFFECTIVE_TEMPLATE

    def test_optimized_template_has_analysis_phases(self):
        """Verify optimized template includes analysis phases."""
        assert "Phase 1" in OPTIMIZED_PROMPT_TEMPLATE
        assert "Phase 2" in OPTIMIZED_PROMPT_TEMPLATE
        assert "Task Understanding" in OPTIMIZED_PROMPT_TEMPLATE
        assert "Failure Pattern" in OPTIMIZED_PROMPT_TEMPLATE

    def test_optimized_template_has_quality_criteria(self):
        """Verify optimized template includes quality criteria."""
        assert "Quality Criteria" in OPTIMIZED_PROMPT_TEMPLATE
        assert "MUST" in OPTIMIZED_PROMPT_TEMPLATE
        assert "must NOT" in OPTIMIZED_PROMPT_TEMPLATE


class TestOptimizedInstructionProposer:
    """Tests for OptimizedInstructionProposer class."""

    def test_init_defaults(self):
        """Test default initialization."""
        proposer = OptimizedInstructionProposer()
        assert proposer.lm is None
        assert proposer.prompt_template == OPTIMIZED_PROMPT_TEMPLATE
        assert proposer.temperature == 0.7
        assert proposer.max_tokens == 2048

    def test_init_custom_template(self):
        """Test initialization with custom template."""
        custom_template = "Custom: {curr_instructions} {inputs_outputs_feedback}"
        proposer = OptimizedInstructionProposer(prompt_template=custom_template)
        assert proposer.prompt_template == custom_template

    def test_init_custom_parameters(self):
        """Test initialization with custom parameters."""
        proposer = OptimizedInstructionProposer(
            temperature=0.9,
            max_tokens=4096,
        )
        assert proposer.temperature == 0.9
        assert proposer.max_tokens == 4096

    def test_format_examples_empty(self):
        """Test formatting empty examples."""
        proposer = OptimizedInstructionProposer()
        result = proposer._format_examples([])
        assert result == "(No examples available)"

    def test_format_examples_single(self):
        """Test formatting a single example."""
        proposer = OptimizedInstructionProposer()
        examples = [
            {
                "Inputs": {"question": "What is 2+2?"},
                "Generated_Outputs": "4",
                "Feedback": "Correct!",
            }
        ]
        result = proposer._format_examples(examples)
        assert "Example 1" in result
        assert "question" in result
        assert "2+2" in result
        assert "4" in result
        assert "Correct!" in result

    def test_format_examples_multiple(self):
        """Test formatting multiple examples."""
        proposer = OptimizedInstructionProposer()
        examples = [
            {
                "Inputs": {"x": "a"},
                "Generated_Outputs": "output1",
                "Feedback": "Good",
            },
            {
                "Inputs": {"x": "b"},
                "Generated_Outputs": "output2",
                "Feedback": "Bad",
            },
        ]
        result = proposer._format_examples(examples)
        assert "Example 1" in result
        assert "Example 2" in result

    def test_format_examples_lowercase_keys(self):
        """Test formatting examples with lowercase keys."""
        proposer = OptimizedInstructionProposer()
        examples = [
            {
                "inputs": {"q": "test"},
                "generated_outputs": "answer",
                "feedback": "feedback text",
            }
        ]
        result = proposer._format_examples(examples)
        assert "test" in result
        assert "answer" in result
        assert "feedback text" in result

    def test_extract_instruction_with_code_block(self):
        """Test extracting instruction from code block."""
        proposer = OptimizedInstructionProposer()
        response = """
        Here's my analysis...

        ```
        This is the new instruction.
        It has multiple lines.
        ```

        That's my proposal.
        """
        result = proposer._extract_instruction(response)
        assert "This is the new instruction" in result
        assert "multiple lines" in result

    def test_extract_instruction_with_language_code_block(self):
        """Test extracting instruction from code block with language tag."""
        proposer = OptimizedInstructionProposer()
        response = """
        ```markdown
        New instruction here.
        ```
        """
        result = proposer._extract_instruction(response)
        assert result == "New instruction here."

    def test_extract_instruction_multiple_code_blocks(self):
        """Test extracting from multiple code blocks (takes last)."""
        proposer = OptimizedInstructionProposer()
        response = """
        First block:
        ```
        Draft instruction
        ```

        Final block:
        ```
        Final instruction
        ```
        """
        result = proposer._extract_instruction(response)
        assert result == "Final instruction"

    def test_extract_instruction_no_code_block(self):
        """Test extracting when no code block present."""
        proposer = OptimizedInstructionProposer()
        response = "Just plain text instruction"
        result = proposer._extract_instruction(response)
        assert result == "Just plain text instruction"


class TestCreateProposer:
    """Tests for create_proposer factory function."""

    def test_create_optimized(self):
        """Test creating optimized variant."""
        proposer = create_proposer("optimized")
        assert proposer.prompt_template == OPTIMIZED_PROMPT_TEMPLATE

    def test_create_concise(self):
        """Test creating concise variant."""
        proposer = create_proposer("concise")
        assert proposer.prompt_template == CONCISE_PROMPT_TEMPLATE

    def test_create_chain_of_thought(self):
        """Test creating chain_of_thought variant."""
        proposer = create_proposer("chain_of_thought")
        assert proposer.prompt_template == CHAIN_OF_THOUGHT_PROMPT_TEMPLATE

    def test_create_structured(self):
        """Test creating structured variant."""
        proposer = create_proposer("structured")
        assert proposer.prompt_template == STRUCTURED_REFLECTION_TEMPLATE

    def test_create_minimal(self):
        """Test creating minimal variant."""
        proposer = create_proposer("minimal")
        assert proposer.prompt_template == MINIMAL_EFFECTIVE_TEMPLATE

    def test_create_unknown_variant(self):
        """Test that unknown variant raises error."""
        with pytest.raises(ValueError, match="Unknown variant"):
            create_proposer("nonexistent")

    def test_create_with_kwargs(self):
        """Test passing additional kwargs."""
        proposer = create_proposer("concise", temperature=0.5, max_tokens=1024)
        assert proposer.temperature == 0.5
        assert proposer.max_tokens == 1024


class TestTemplateInfo:
    """Tests for template info utilities."""

    def test_get_template_info_returns_all_variants(self):
        """Test that get_template_info returns all variants."""
        info = get_template_info()
        assert "optimized" in info
        assert "concise" in info
        assert "chain_of_thought" in info
        assert "structured" in info
        assert "minimal" in info

    def test_get_template_info_structure(self):
        """Test that template info has expected structure."""
        info = get_template_info()
        for name, props in info.items():
            assert "template" in props
            assert "description" in props
            assert "best_for" in props
            assert "token_overhead" in props

    def test_compare_templates_returns_markdown(self):
        """Test that compare_templates returns markdown."""
        result = compare_templates()
        assert "# Template Comparison" in result
        assert "|" in result  # Table markers
        assert "optimized" in result
        assert "concise" in result
