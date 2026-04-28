#!/usr/bin/env python3
"""
RAG Experiment Runner Template

This script provides a robust framework for running RAG experiments
with proper error handling, checkpointing, and result collection.

Usage:
    python experiment_runner_template.py --config exp1_config.json
"""

import gc
import json
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""
    name: str
    embedding_model: str
    chunking_strategy: str
    retrieval_strategy: str
    corpus_path: str
    top_k: int = 5


@dataclass
class ExperimentMetrics:
    """Metrics from RAGAS evaluation."""
    context_recall: float
    context_precision: float
    faithfulness: float
    answer_relevancy: float


@dataclass
class ExperimentResult:
    """Complete result from one experiment run."""
    config: dict
    metrics: dict
    duration_seconds: float
    timestamp: str
    error: str | None = None


class CheckpointManager:
    """Manages experiment checkpoints for resume capability."""
    
    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = checkpoint_path
    
    def load(self) -> tuple[list[dict], set[str]]:
        """Load existing checkpoint. Returns (results, completed_configs)."""
        if self.checkpoint_path.exists():
            data = json.loads(self.checkpoint_path.read_text())
            results = data.get("results", [])
            completed = {r["config"]["name"] for r in results if "error" not in r}
            return results, completed
        return [], set()
    
    def save(self, results: list[dict]) -> None:
        """Save checkpoint with current results."""
        data = {
            "timestamp": datetime.now().isoformat(),
            "num_completed": len([r for r in results if "error" not in r]),
            "num_failed": len([r for r in results if "error" in r]),
            "results": results,
        }
        self.checkpoint_path.write_text(json.dumps(data, indent=2, default=str))


class ResourceManager:
    """Manages cleanup of LlamaIndex resources between runs."""
    
    @staticmethod
    def cleanup():
        """Clean up LlamaIndex global state and force garbage collection."""
        try:
            from llama_index.core import Settings
            Settings.llm = None
            Settings.embed_model = None
        except ImportError:
            pass
        gc.collect()


class ExperimentRunner:
    """
    Runs RAG experiments with error handling and checkpointing.
    
    Example usage:
        runner = ExperimentRunner(output_dir=Path("results/exp1"))
        results = runner.run_all(configurations, queries)
    """
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint = CheckpointManager(output_dir / "checkpoint.json")
    
    def run_single(self, config: ExperimentConfig, queries: list[dict]) -> ExperimentResult:
        """
        Run a single experiment configuration.
        
        Override this method with your actual experiment logic.
        """
        start_time = time.time()
        
        # Placeholder - replace with actual experiment logic
        # This would include:
        # 1. Load corpus from config.corpus_path
        # 2. Build index with config.embedding_model and config.chunking_strategy
        # 3. Create retriever with config.retrieval_strategy
        # 4. Run queries and collect results
        # 5. Evaluate with RAGAS
        
        # Simulated metrics (replace with actual)
        metrics = {
            "context_recall": 0.75,
            "context_precision": 0.70,
            "faithfulness": 0.85,
            "answer_relevancy": 0.80,
        }
        
        duration = time.time() - start_time
        
        return ExperimentResult(
            config=asdict(config) if hasattr(config, '__dataclass_fields__') else config.__dict__,
            metrics=metrics,
            duration_seconds=duration,
            timestamp=datetime.now().isoformat(),
        )
    
    def run_all(
        self,
        configurations: list[ExperimentConfig],
        queries: list[dict],
        resume: bool = True,
    ) -> list[dict]:
        """
        Run all experiment configurations with checkpointing.
        
        Args:
            configurations: List of experiment configs to run
            queries: List of query dicts with 'question' and 'ground_truth'
            resume: Whether to skip already-completed configurations
        
        Returns:
            List of result dictionaries
        """
        # Load existing checkpoint if resuming
        results, completed_configs = [], set()
        if resume:
            results, completed_configs = self.checkpoint.load()
            if completed_configs:
                print(f"Resuming: {len(completed_configs)} experiments already complete")
        
        # Run experiments
        for config in tqdm(configurations, desc="Experiments"):
            # Skip if already completed
            if config.name in completed_configs:
                tqdm.write(f"  Skipping {config.name} (already complete)")
                continue
            
            try:
                # Run experiment
                result = self.run_single(config, queries)
                result_dict = asdict(result) if hasattr(result, '__dataclass_fields__') else result.__dict__
                results.append(result_dict)
                
                # Log success
                recall = result.metrics.get("context_recall", 0)
                tqdm.write(f"  ✓ {config.name}: recall={recall:.3f}")
                
            except Exception as e:
                # Log and record failure
                tqdm.write(f"  ✗ {config.name}: {e}")
                results.append({
                    "config": asdict(config) if hasattr(config, '__dataclass_fields__') else config.__dict__,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat(),
                })
            
            finally:
                # Always cleanup and checkpoint
                ResourceManager.cleanup()
                self.checkpoint.save(results)
        
        # Save final summary
        self._save_summary(results)
        
        return results
    
    def _save_summary(self, results: list[dict]) -> None:
        """Save final experiment summary."""
        successful = [r for r in results if "error" not in r]
        failed = [r for r in results if "error" in r]
        
        summary = {
            "experiment": self.output_dir.name,
            "timestamp": datetime.now().isoformat(),
            "total_runs": len(results),
            "successful": len(successful),
            "failed": len(failed),
            "results": results,
        }
        
        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, default=str))
        print(f"\nSaved summary to {summary_path}")
        print(f"  Successful: {len(successful)}/{len(results)}")
        if failed:
            print(f"  Failed: {[r['config']['name'] for r in failed]}")


def main():
    """Example usage of ExperimentRunner."""
    
    # Define configurations
    configurations = [
        ExperimentConfig(
            name="clean_fixed_512",
            embedding_model="text-embedding-3-small",
            chunking_strategy="fixed_512",
            retrieval_strategy="vector_only",
            corpus_path="data/clean",
        ),
        ExperimentConfig(
            name="clean_sentence",
            embedding_model="text-embedding-3-small",
            chunking_strategy="sentence",
            retrieval_strategy="vector_only",
            corpus_path="data/clean",
        ),
        # Add more configurations...
    ]
    
    # Define queries
    queries = [
        {"question": "What is RAG?", "ground_truth": "Retrieval Augmented Generation"},
        # Add more queries...
    ]
    
    # Run experiments
    runner = ExperimentRunner(output_dir=Path("results/example"))
    results = runner.run_all(configurations, queries)
    
    print(f"\nCompleted {len(results)} experiments")


if __name__ == "__main__":
    main()
