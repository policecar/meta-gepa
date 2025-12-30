# Meta-GEPA: Optimized Prompt Templates for DSPy's GEPA Optimizer

Meta-GEPA provides enhanced instruction proposers for [DSPy's GEPA optimizer](https://dspy.ai/api/optimizers/GEPA) that leverage advanced prompt engineering techniques to generate better instructions during optimization.

## Why Meta-GEPA?

GEPA (Genetic-Pareto optimization) is a powerful prompt optimizer that uses LLM reflection to evolve better prompts. However, the default instruction proposer uses a relatively simple prompt template. Meta-GEPA improves this with:

1. **Expert Persona Framing** - Positions the LLM as an expert prompt engineer
2. **Structured Analysis Phases** - Explicit phases for task understanding, failure analysis, and success pattern extraction
3. **Chain-of-Thought Reasoning** - Step-by-step analysis before instruction generation
4. **Quality Criteria** - Explicit requirements for good instructions
5. **Self-Review Mechanism** - Built-in verification step
6. **Anti-Pattern Awareness** - Guidance on what to avoid
7. **Specificity Requirements** - Encourages concrete, actionable instructions

## Installation

```bash
pip install meta-gepa
```

Or install from source:

```bash
git clone https://github.com/policecar/meta-gepa.git
cd meta-gepa
pip install -e .
```

## Quick Start

```python
import dspy
from meta_gepa import OptimizedInstructionProposer

# Configure DSPy
lm = dspy.LM("openai/gpt-4o-mini")
dspy.configure(lm=lm)

# Create the optimized proposer
proposer = OptimizedInstructionProposer()

# Use with GEPA
optimizer = dspy.GEPA(
    metric=your_metric,
    propose_instructions=proposer,
    num_iterations=5,
)

optimized_program = optimizer.compile(your_program, trainset=trainset)
```

## Template Variants

Meta-GEPA includes several prompt template variants optimized for different use cases:

| Template | Best For | Token Overhead |
|----------|----------|----------------|
| `optimized` (default) | Complex tasks requiring thorough analysis | High |
| `concise` | Balancing quality with efficiency | Medium |
| `chain_of_thought` | Tasks requiring careful logical analysis | Medium-High |
| `structured` | Tasks with many distinct failure modes | Medium |
| `minimal` | Simple tasks or limited token budget | Low |

### Using Different Templates

```python
from meta_gepa import create_proposer

# Use concise template for faster optimization
proposer = create_proposer("concise")

# Use chain-of-thought for complex reasoning tasks
proposer = create_proposer("chain_of_thought")

# Use structured template for tasks with many failure modes
proposer = create_proposer("structured")
```

## The Optimized Template

Here's what the default optimized template does differently:

### Default GEPA Template
```
I provided an assistant with the following instructions...
Your task is to write a new instruction for the assistant.
Read the inputs carefully...
```

### Meta-GEPA Optimized Template

```
You are an expert prompt engineer specializing in instruction optimization...

## Your Analysis Process

Work through these phases systematically:

### Phase 1: Task Understanding
- What is the core task?
- What is the input/output format?
- What domain knowledge is required?

### Phase 2: Failure Pattern Analysis
- What specific errors occurred?
- What patterns caused failures?
- What was missing?

### Phase 3: Success Pattern Analysis
- What strategies worked?
- What should be preserved?

### Phase 4: Gap Analysis
- What's missing from the current instruction?
- What needs to be made explicit?

## Quality Criteria
Your instruction MUST:
1. Be specific and actionable
2. Encode domain knowledge
3. Address failure patterns
4. Preserve success patterns
5. Define output format
6. Handle edge cases

Your instruction must NOT:
- Be overly verbose
- Use vague language
- Omit critical domain knowledge
```

## Custom Configuration

```python
from meta_gepa import OptimizedInstructionProposer

# Use a stronger model for reflection
reflection_lm = dspy.LM("openai/gpt-4o")

proposer = OptimizedInstructionProposer(
    lm=reflection_lm,           # Specific LM for proposals
    temperature=0.8,             # Higher for more creative proposals
    max_tokens=4096,             # More tokens for complex instructions
)
```

## API Reference

### `OptimizedInstructionProposer`

Main proposer class implementing the `ProposalFn` protocol.

**Parameters:**
- `lm` - Language model to use (defaults to `dspy.settings.lm`)
- `prompt_template` - Custom prompt template (defaults to `OPTIMIZED_PROMPT_TEMPLATE`)
- `temperature` - Sampling temperature (default: 0.7)
- `max_tokens` - Maximum response tokens (default: 2048)

### `create_proposer(variant, lm=None, **kwargs)`

Factory function to create proposers with predefined templates.

**Parameters:**
- `variant` - One of: "optimized", "concise", "chain_of_thought", "structured", "minimal"
- `lm` - Language model to use
- `**kwargs` - Additional arguments for `OptimizedInstructionProposer`

### Template Constants

- `OPTIMIZED_PROMPT_TEMPLATE` - Comprehensive multi-phase analysis
- `CONCISE_PROMPT_TEMPLATE` - Streamlined version
- `CHAIN_OF_THOUGHT_PROMPT_TEMPLATE` - Step-by-step reasoning
- `STRUCTURED_REFLECTION_TEMPLATE` - Table-based tracking
- `MINIMAL_EFFECTIVE_TEMPLATE` - Minimal overhead

## Contributing

Contributions welcome! Areas of interest:

- Additional template variants for specific domains
- Empirical comparisons of template effectiveness
- Integration with other DSPy optimizers
- Multi-modal instruction optimization

## References

- [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457) (Agrawal et al., 2025)
- [DSPy GEPA Documentation](https://dspy.ai/api/optimizers/GEPA)
- [GEPA GitHub Repository](https://github.com/gepa-ai/gepa)

## License

MIT License
