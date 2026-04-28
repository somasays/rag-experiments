# CLAUDE.md - RAG Reliability Experiments

## Project Goal

Run 73 controlled experiments to answer: **"When do RAG optimizations actually help?"**

Output: Data-driven article series demonstrating Principal Engineer-level experimental rigor.

## Skills

**IMPORTANT:** Read the relevant skill BEFORE starting any task.

| Task | Skill to Load |
|------|---------------|
| Writing Python code | `skills/developing-experiment-code/SKILL.md` |
| Running experiments | `skills/running-rag-experiments/SKILL.md` |
| Evaluating with RAGAS | `skills/evaluating-with-ragas/SKILL.md` |
| Building corpora | `skills/building-test-corpora/SKILL.md` |
| Analyzing results | `skills/analyzing-experiment-results/SKILL.md` |

## Project Structure

```
rag-experiments/
├── CLAUDE.md              # This file
├── .claude/skills/        # Claude Code skills (read these!)
├── src/rag_experiments/   # Main package
├── scripts/               # Executable scripts
├── data/                  # Corpora (clean/mixed/messy/scale)
├── testsets/              # Query CSV files
└── results/               # Experiment outputs
└── docs/                  # Project and Execution docs
```

## The Four Experiments

| # | Question | Configs |
|---|----------|---------|
| 1 | Does corpus messiness determine chunking ROI? | 12 |
| 2 | Do complex queries need complex retrieval? | 16 |
| 3 | Can embedding + chunking be optimized independently? | 36 |
| 4 | Does scale change optimal strategy? | 9 |

## Quick Commands

```bash
# Setup
uv sync
cp .env.template .env  # Add OPENAI_API_KEY

# Validate before running
python scripts/validate_experiment_setup.py

# Build data
python scripts/build_corpora.py
python scripts/build_queries.py

# Run experiments
python scripts/run_all_experiments.py

# Analyze
python scripts/analyze_results.py
```

## Critical Rules

**YOU MUST:**
- Never include "CLAUDE" in commit messages
- Read the relevant skill before starting any task
- Validate after creating each Python file (`uv run python -c "from module import X"`)
- Save checkpoints after every experiment run
- Call `gc.collect()` between experiments

**YOU MUST NOT:**
- Write >100 lines without testing
- Let single failures crash entire experiment batches
- Skip validation steps to "save time"

## Tech Stack

| Component | Choice |
|-----------|--------|
| Embeddings | text-embedding-3-small/large, bge-small, bge-m3 |
| Evaluation | gpt-4o-mini (RAGAS) |
| Generation | Ollama mistral:7b |
| Vector Store | ChromaDB |

**Primary metric:** `context_recall`

## Execution Phases

| Phase | Validation |
|-------|------------|
| 1. Setup | `uv sync` works |
| 2. Infrastructure | All imports work |
| 3. Corpora | 4 directories with 10+ files each |
| 4. Queries | 4 CSV files with 10+ rows each |
| 5. Experiments | 4 summary.json files |
| 6. Analysis | Report generated |
| 7. Article | Draft complete |

**Run validation after each phase.**

## Reference

See `docs/EXPERIMENT-DESIGN.md` for detailed context of overall experiment design.
See `docs/EXECUTION-PLAN.md` for detailed phase-by-phase instructions with code.

