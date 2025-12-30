"""
Optimized Instruction Proposer for GEPA

This module provides an enhanced instruction proposer that uses advanced
prompt engineering techniques to generate better instructions during
GEPA optimization.

The key improvements over the default GEPA proposer include:
1. Expert persona framing for prompt engineering mindset
2. Structured multi-phase analysis (task understanding, failure patterns, success patterns)
3. Chain-of-thought reasoning before instruction generation
4. Explicit quality criteria for good instructions
5. Self-review mechanism for refinement
6. Anti-pattern awareness to avoid common pitfalls
7. Specificity requirements for actionable instructions
"""

from typing import Any, Mapping, Sequence


# =============================================================================
# OPTIMIZED PROMPT TEMPLATE
# =============================================================================

OPTIMIZED_PROMPT_TEMPLATE = '''You are an expert prompt engineer specializing in instruction optimization. Your task is to analyze execution traces and craft a significantly improved instruction for an AI assistant.

## Current Instruction Being Optimized

```
{curr_instructions}
```

## Execution Examples with Feedback

Below are examples showing: task inputs → assistant outputs → evaluation feedback.

```
{inputs_outputs_feedback}
```

---

## Your Analysis Process

Work through these phases systematically before writing the new instruction:

### Phase 1: Task Understanding
Analyze the examples to understand:
- What is the core task the assistant must perform?
- What is the input format and what information is typically provided?
- What is the expected output format and structure?
- What domain knowledge is required (terminology, conventions, constraints)?

### Phase 2: Failure Pattern Analysis
Examine cases with negative feedback or poor outputs:
- What specific errors or shortcomings occurred?
- Are there recurring failure patterns across multiple examples?
- What knowledge, reasoning steps, or constraints were missing?
- Were there format/structure violations?

### Phase 3: Success Pattern Analysis
Examine cases with positive feedback or good outputs:
- What strategies led to successful outputs?
- What reasoning patterns or approaches worked well?
- What specific details or structure helped?

### Phase 4: Gap Analysis
Compare current instruction against observed needs:
- What critical information is missing from the current instruction?
- What ambiguities in the current instruction led to failures?
- What implicit knowledge needs to be made explicit?

---

## Quality Criteria for Your New Instruction

Your instruction MUST:
1. **Be specific and actionable** - Include concrete steps, not vague guidance
2. **Encode domain knowledge** - Explicitly state facts, conventions, and constraints discovered from examples
3. **Address failure patterns** - Directly prevent the observed failure modes
4. **Preserve success patterns** - Retain strategies that worked well
5. **Define output format** - Clearly specify the expected response structure
6. **Include edge case handling** - Address boundary conditions observed in examples

Your instruction must NOT:
- Be overly verbose or include unnecessary filler
- Use vague language like "be careful" or "try to" without specifics
- Omit critical domain knowledge that the assistant won't have access to
- Focus only on failures while losing successful strategies

---

## Generate Improved Instruction

Based on your analysis, write an improved instruction that addresses all identified issues.

Think step-by-step:
1. First, briefly summarize the key insights from each analysis phase
2. Then, draft the new instruction incorporating all improvements
3. Finally, review your instruction against the quality criteria

Provide your improved instruction within ``` blocks.
'''


# =============================================================================
# ALTERNATIVE PROMPT TEMPLATES
# =============================================================================

CONCISE_PROMPT_TEMPLATE = '''You are an expert prompt engineer. Analyze these execution traces and write an improved instruction.

## Current Instruction
```
{curr_instructions}
```

## Execution Examples (Input → Output → Feedback)
```
{inputs_outputs_feedback}
```

---

**Analyze systematically:**
1. **Task**: What must the assistant do? What's the input/output format?
2. **Failures**: What went wrong? What patterns caused errors?
3. **Successes**: What strategies worked? What should be preserved?
4. **Gaps**: What knowledge/constraints are missing from the instruction?

**Write an improved instruction that:**
- Encodes all discovered domain knowledge and constraints
- Directly prevents observed failure patterns
- Preserves successful strategies
- Specifies the exact output format expected
- Is specific and actionable (no vague guidance)

Provide the new instruction within ``` blocks.
'''


CHAIN_OF_THOUGHT_PROMPT_TEMPLATE = '''You are an expert prompt engineer optimizing an instruction for an AI assistant.

## Current Instruction
```
{curr_instructions}
```

## Execution Traces with Feedback
```
{inputs_outputs_feedback}
```

---

Let's analyze this step by step:

**Step 1 - Understand the Task:**
Read the examples carefully. What is the assistant supposed to do? What input does it receive and what output should it produce?

**Step 2 - Identify What Went Wrong:**
Look at examples with negative feedback. List each specific failure and its likely cause.

**Step 3 - Identify What Worked:**
Look at examples with positive feedback. What strategies or approaches led to success?

**Step 4 - Extract Domain Knowledge:**
What facts, rules, conventions, or constraints are evident from the examples that the assistant needs to know? These may not be obvious without seeing the examples.

**Step 5 - Synthesize Improvements:**
How can you modify the instruction to:
- Prevent each failure pattern you identified
- Preserve successful strategies
- Encode essential domain knowledge
- Clarify any ambiguities

**Step 6 - Write the Improved Instruction:**
Based on your analysis, write a clear, specific, actionable instruction. Include all necessary domain knowledge since the assistant won't have access to these examples.

Provide the new instruction within ``` blocks.
'''


STRUCTURED_REFLECTION_TEMPLATE = '''# Instruction Optimization Task

You are optimizing prompts for an AI assistant. Your goal: analyze execution data and produce a better instruction.

## Context

**Current Instruction:**
```
{curr_instructions}
```

**Execution Data (Input → Output → Feedback):**
```
{inputs_outputs_feedback}
```

---

## Required Analysis

Complete each section before writing your improved instruction:

### 1. Task Specification
- Primary objective:
- Input format/components:
- Required output format:
- Key constraints:

### 2. Failure Inventory
For each failure observed:
| Example | What Failed | Root Cause | Fix Needed |
|---------|-------------|------------|------------|
(Fill in based on examples with negative feedback)

### 3. Success Factors
What approaches/strategies led to good outputs:
-
-

### 4. Knowledge Requirements
Domain-specific facts the assistant must know:
-
-

### 5. Instruction Gaps
What the current instruction is missing or unclear about:
-
-

---

## Improved Instruction

Based on your analysis, write a comprehensive instruction that:
✓ Clearly states the task objective
✓ Specifies input/output formats
✓ Includes all required domain knowledge
✓ Addresses every failure pattern
✓ Incorporates successful strategies
✓ Handles edge cases

Provide the new instruction within ``` blocks.
'''


MINIMAL_EFFECTIVE_TEMPLATE = '''Optimize this instruction based on execution feedback.

**Current:**
```
{curr_instructions}
```

**Examples (Input → Output → Feedback):**
```
{inputs_outputs_feedback}
```

---

Analyze failures and successes. Write a better instruction that:
1. Fixes observed failure patterns
2. Keeps what worked
3. Adds missing domain knowledge
4. Is specific and complete

New instruction (in ``` blocks):
'''


# =============================================================================
# PROPOSER IMPLEMENTATION
# =============================================================================

class OptimizedInstructionProposer:
    """
    An optimized instruction proposer for GEPA that uses enhanced prompt
    templates to generate better instructions.

    This class implements the ProposalFn protocol expected by GEPA, allowing
    it to be used as a drop-in replacement for the default proposer.

    Attributes:
        lm: The language model to use for generating proposals.
        prompt_template: The template to use for reflection prompts.

    Example:
        ```python
        import dspy
        from meta_gepa import OptimizedInstructionProposer

        # Create proposer with custom LM
        proposer = OptimizedInstructionProposer(
            lm=dspy.LM("openai/gpt-4o"),
        )

        # Use with GEPA
        optimizer = dspy.GEPA(
            propose_instructions=proposer,
            # ... other args
        )
        ```
    """

    def __init__(
        self,
        lm=None,
        prompt_template: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        """
        Initialize the optimized proposer.

        Args:
            lm: Language model to use. If None, uses dspy.settings.lm.
            prompt_template: Custom prompt template. Defaults to OPTIMIZED_PROMPT_TEMPLATE.
            temperature: Sampling temperature for generation.
            max_tokens: Maximum tokens in the response.
        """
        self.lm = lm
        self.prompt_template = prompt_template or OPTIMIZED_PROMPT_TEMPLATE
        self.temperature = temperature
        self.max_tokens = max_tokens

    def __call__(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        """
        Generate improved instructions for the specified components.

        This method implements the ProposalFn protocol expected by GEPA.

        Args:
            candidate: Current component name to instruction mapping.
            reflective_dataset: Mapping from component names to lists of
                ReflectiveExample dicts with keys: Inputs, Generated_Outputs, Feedback.
            components_to_update: List of component names to generate new
                instructions for.

        Returns:
            Dictionary mapping component names to improved instructions.
        """
        try:
            import dspy
        except ImportError:
            raise ImportError(
                "DSPy is required for OptimizedInstructionProposer. "
                "Install it with: pip install dspy"
            )

        lm = self.lm or dspy.settings.lm
        if lm is None:
            raise ValueError("No language model configured. Set dspy.settings.lm or pass lm to __init__.")

        proposals = {}

        for component_name in components_to_update:
            curr_instructions = candidate.get(component_name, "")
            examples = reflective_dataset.get(component_name, [])

            # Format examples into structured markdown
            formatted_examples = self._format_examples(examples)

            # Build the reflection prompt
            prompt = self.prompt_template.format(
                curr_instructions=curr_instructions,
                inputs_outputs_feedback=formatted_examples,
            )

            # Generate the new instruction
            response = lm(
                prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            # Handle response format (could be string or list)
            if isinstance(response, list):
                response_text = response[0] if response else ""
            else:
                response_text = str(response)

            # Extract instruction from code blocks
            new_instruction = self._extract_instruction(response_text)
            proposals[component_name] = new_instruction

        return proposals

    def _format_examples(
        self,
        examples: Sequence[Mapping[str, Any]],
    ) -> str:
        """Format ReflectiveExample data into structured markdown."""
        if not examples:
            return "(No examples available)"

        parts = []
        for i, ex in enumerate(examples, 1):
            inputs = ex.get("Inputs", ex.get("inputs", {}))
            outputs = ex.get("Generated_Outputs", ex.get("generated_outputs", ""))
            feedback = ex.get("Feedback", ex.get("feedback", ""))

            parts.append(f"### Example {i}")
            parts.append("")
            parts.append("**Inputs:**")
            if isinstance(inputs, dict):
                for key, value in inputs.items():
                    parts.append(f"- {key}: {value}")
            else:
                parts.append(f"{inputs}")
            parts.append("")
            parts.append("**Generated Output:**")
            parts.append(f"{outputs}")
            parts.append("")
            parts.append("**Feedback:**")
            parts.append(f"{feedback}")
            parts.append("")
            parts.append("---")
            parts.append("")

        return "\n".join(parts)

    def _extract_instruction(self, response: str) -> str:
        """Extract instruction from response, looking for code blocks."""
        import re

        # Look for content within ``` blocks
        pattern = r"```(?:\w*\n)?(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)

        if matches:
            # Return the last code block (most likely the final instruction)
            return matches[-1].strip()

        # If no code blocks, return the full response stripped
        return response.strip()


# =============================================================================
# FACTORY FUNCTIONS FOR COMMON CONFIGURATIONS
# =============================================================================

def create_proposer(
    variant: str = "optimized",
    lm=None,
    **kwargs,
) -> OptimizedInstructionProposer:
    """
    Create an instruction proposer with a predefined template variant.

    Args:
        variant: One of "optimized", "concise", "chain_of_thought",
                 "structured", or "minimal".
        lm: Language model to use.
        **kwargs: Additional arguments passed to OptimizedInstructionProposer.

    Returns:
        Configured OptimizedInstructionProposer instance.

    Example:
        ```python
        from meta_gepa import create_proposer

        # Use concise template for faster optimization
        proposer = create_proposer("concise")

        # Use chain-of-thought for complex tasks
        proposer = create_proposer("chain_of_thought")
        ```
    """
    templates = {
        "optimized": OPTIMIZED_PROMPT_TEMPLATE,
        "concise": CONCISE_PROMPT_TEMPLATE,
        "chain_of_thought": CHAIN_OF_THOUGHT_PROMPT_TEMPLATE,
        "structured": STRUCTURED_REFLECTION_TEMPLATE,
        "minimal": MINIMAL_EFFECTIVE_TEMPLATE,
    }

    if variant not in templates:
        raise ValueError(
            f"Unknown variant '{variant}'. Choose from: {list(templates.keys())}"
        )

    return OptimizedInstructionProposer(
        lm=lm,
        prompt_template=templates[variant],
        **kwargs,
    )


# =============================================================================
# TEMPLATE COMPARISON UTILITIES
# =============================================================================

def get_template_info() -> dict[str, dict[str, Any]]:
    """
    Get information about all available prompt templates.

    Returns:
        Dictionary mapping template names to their properties.
    """
    return {
        "optimized": {
            "template": OPTIMIZED_PROMPT_TEMPLATE,
            "description": "Comprehensive template with structured analysis phases, quality criteria, and self-review.",
            "best_for": "Complex tasks requiring thorough analysis",
            "token_overhead": "High",
        },
        "concise": {
            "template": CONCISE_PROMPT_TEMPLATE,
            "description": "Streamlined template that maintains key analysis steps in condensed form.",
            "best_for": "Balancing quality with efficiency",
            "token_overhead": "Medium",
        },
        "chain_of_thought": {
            "template": CHAIN_OF_THOUGHT_PROMPT_TEMPLATE,
            "description": "Step-by-step reasoning template inspired by chain-of-thought prompting.",
            "best_for": "Tasks requiring careful logical analysis",
            "token_overhead": "Medium-High",
        },
        "structured": {
            "template": STRUCTURED_REFLECTION_TEMPLATE,
            "description": "Table-based template for systematic failure and success tracking.",
            "best_for": "Tasks with many distinct failure modes",
            "token_overhead": "Medium",
        },
        "minimal": {
            "template": MINIMAL_EFFECTIVE_TEMPLATE,
            "description": "Minimal template for maximum efficiency with essential guidance only.",
            "best_for": "Simple tasks or when token budget is limited",
            "token_overhead": "Low",
        },
    }


def compare_templates() -> str:
    """
    Generate a comparison table of all available templates.

    Returns:
        Markdown-formatted comparison table.
    """
    info = get_template_info()

    lines = [
        "# Template Comparison",
        "",
        "| Template | Best For | Token Overhead |",
        "|----------|----------|----------------|",
    ]

    for name, props in info.items():
        lines.append(f"| {name} | {props['best_for']} | {props['token_overhead']} |")

    lines.extend([
        "",
        "## Descriptions",
        "",
    ])

    for name, props in info.items():
        lines.append(f"### {name}")
        lines.append(f"{props['description']}")
        lines.append("")

    return "\n".join(lines)
