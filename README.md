# Meta-GEPA: Optimized Prompt Templates for DSPy's GEPA Optimizer

Meta-GEPA provides enhanced instruction proposers for [DSPy's GEPA optimizer](https://dspy.ai/api/optimizers/GEPA) that leverage advanced prompt engineering techniques to generate better instructions during optimization.

## Two Approaches

### 1. Hand-Crafted Templates
Pre-optimized prompt templates designed with prompt engineering best practices.

### 2. Meta-Optimization (GEPA optimizing GEPA)
Use GEPA itself to optimize its own proposer template! This is a principled, data-driven approach where GEPA's reflective optimization is applied to the proposer prompt.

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

### Use the Pre-Optimized Template (Recommended)

A template optimized on diverse benchmarks is included and ready to use:

```python
import dspy
from meta_gepa import get_cached_proposer

# Get the pre-optimized proposer
proposer, metadata = get_cached_proposer()

# Use with GEPA
optimizer = dspy.GEPA(
    metric=your_metric,
    propose_instructions=proposer,
    num_iterations=5,
)

optimized_program = optimizer.compile(your_program, trainset=trainset)
```

### Run Your Own Meta-Optimization (Monthly)

For best results on your specific tasks, run meta-optimization periodically:

```bash
# Run meta-optimization on 7 diverse benchmarks
python -m meta_gepa.optimize_proposer --iterations 5

# Or with a stronger model
python -m meta_gepa.optimize_proposer --model openai/gpt-4o --iterations 10
```

The optimized template is cached and automatically used by `get_cached_proposer()`.

### Manual Template Selection

You can also use any of the hand-crafted templates:

```python
from meta_gepa import OptimizedInstructionProposer, create_proposer

# Use the comprehensive template
proposer = OptimizedInstructionProposer()

# Or a specific variant
proposer = create_proposer("concise")  # Faster, less tokens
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

## Meta-Optimization: GEPA Optimizing Itself

The most principled approach is to use GEPA to optimize its own proposer template. This treats the proposer as a DSPy module and uses GEPA's reflective optimization on it.

```python
from meta_gepa import MetaGEPA, run_meta_optimization

# Define your task
class MyTask(dspy.Module):
    def __init__(self):
        self.predict = dspy.ChainOfThought("input -> output")
    def forward(self, input):
        return self.predict(input=input)

# Run meta-optimization
optimized_template, history = run_meta_optimization(
    task_program=MyTask(),
    task_metric=your_metric,
    task_trainset=your_trainset,
    num_meta_iterations=5,
)

# Use the optimized template
proposer = OptimizedInstructionProposer(prompt_template=optimized_template)
```

### How Meta-Optimization Works

1. **Proposer as Module**: The instruction proposer is treated as a DSPy module with signature `(current_instruction, execution_traces) -> proposed_instruction`

2. **Nested Evaluation**: The metric evaluates whether proposed instructions actually improve the target task:
   - Take the proposed instruction
   - Apply it to the task program
   - Measure improvement on evaluation examples

3. **GEPA on Proposer**: GEPA optimizes the proposer's instructions using the same reflective evolution it uses for other tasks

```
┌─────────────────────────────────────────────────────────────┐
│                    Meta-Optimization Loop                    │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │   Proposer   │───>│  Proposed    │───>│   Evaluate   │  │
│  │   Template   │    │  Instruction │    │   on Task    │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│         ▲                                       │           │
│         │              ┌──────────────┐         │           │
│         └──────────────│    GEPA      │<────────┘           │
│                        │   Reflect    │                     │
│                        └──────────────┘                     │
└─────────────────────────────────────────────────────────────┘
```

### MetaGEPA Class

For more control, use the `MetaGEPA` class directly:

```python
from meta_gepa import MetaGEPA

meta = MetaGEPA(
    task_program=MyTask(),
    task_metric=my_metric,
    task_eval_set=eval_examples,
    reflection_lm=dspy.LM("openai/gpt-4o"),  # Strong model for meta-reflection
)

# Create training data from optimization logs
proposer_trainset = meta.create_proposer_trainset(optimization_logs)

# Run meta-optimization
optimized_proposer = meta.optimize(
    proposer_trainset=proposer_trainset,
    num_iterations=5,
)

# Extract the optimized template
template = meta.extract_optimized_template(optimized_proposer)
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
- `DEFAULT_GEPA_PROPOSER_TEMPLATE` - The original GEPA template (for comparison)

### `MetaGEPA`

Class for meta-optimizing GEPA's proposer template.

**Parameters:**
- `task_program` - DSPy program for the target task
- `task_metric` - Evaluation metric for the task
- `task_eval_set` - Evaluation examples
- `reflection_lm` - LM to use for meta-optimization

**Methods:**
- `optimize(proposer_trainset, num_iterations)` - Run meta-optimization
- `create_proposer_trainset(optimization_logs)` - Create training data
- `extract_optimized_template(optimized_proposer)` - Extract the template

### `run_meta_optimization(...)`

Convenience function for end-to-end meta-optimization.

**Parameters:**
- `task_program` - DSPy program for the target task
- `task_metric` - Evaluation metric
- `task_trainset` - Training examples
- `num_meta_iterations` - Number of iterations (default: 5)
- `verbose` - Print progress (default: True)

**Returns:** `(optimized_template, history)`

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
