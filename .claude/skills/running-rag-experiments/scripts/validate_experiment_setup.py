#!/usr/bin/env python3
"""
Validate experiment setup before running.

Usage:
    python scripts/validate_experiment_setup.py

Expected output on success:
    All checks passed. Ready to run experiments.
"""

import os
import sys
from pathlib import Path

def check_openai_key():
    """Check OPENAI_API_KEY is set."""
    key = os.getenv("OPENAI_API_KEY", "")
    if not key or not key.startswith("sk-"):
        return False, "OPENAI_API_KEY not set or invalid"
    return True, "OpenAI API key configured"

def check_ollama():
    """Check Ollama is running with mistral model."""
    try:
        import httpx
        response = httpx.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code != 200:
            return False, "Ollama not responding"
        
        models = response.json().get("models", [])
        model_names = [m.get("name", "") for m in models]
        
        if not any("mistral" in name for name in model_names):
            return False, "mistral model not found. Run: ollama pull mistral:7b"
        
        return True, "Ollama running with mistral"
    except Exception as e:
        return False, f"Ollama check failed: {e}"

def check_corpora():
    """Check corpus directories exist and have files."""
    data_dir = Path("data")
    required = ["clean", "mixed", "messy"]
    
    for corpus in required:
        corpus_dir = data_dir / corpus
        if not corpus_dir.exists():
            return False, f"Corpus directory missing: {corpus_dir}"
        
        files = list(corpus_dir.glob("*"))
        if len(files) < 10:
            return False, f"Corpus {corpus} has only {len(files)} files (need 10+)"
    
    return True, "Corpora exist with sufficient files"

def check_queries():
    """Check query test sets exist."""
    testsets_dir = Path("testsets")
    required = ["exp1", "exp2", "exp3", "exp4"]
    
    for exp in required:
        query_file = testsets_dir / exp / "queries.csv"
        if not query_file.exists():
            return False, f"Query file missing: {query_file}"
        
        with open(query_file) as f:
            lines = sum(1 for _ in f) - 1  # Minus header
        
        if lines < 10:
            return False, f"{exp} has only {lines} queries (need 10+)"
    
    return True, "Query test sets exist"

def check_output_dirs():
    """Ensure output directories exist."""
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    for exp in ["exp1_corpus_complexity", "exp2_query_complexity", 
                "exp3_interactions", "exp4_scale"]:
        (results_dir / exp).mkdir(exist_ok=True)
    
    return True, "Output directories ready"

def main():
    checks = [
        ("OpenAI API", check_openai_key),
        ("Ollama", check_ollama),
        ("Corpora", check_corpora),
        ("Queries", check_queries),
        ("Output dirs", check_output_dirs),
    ]
    
    all_passed = True
    print("Validating experiment setup...\n")
    
    for name, check_fn in checks:
        passed, message = check_fn()
        status = "✓" if passed else "✗"
        print(f"  {status} {name}: {message}")
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("All checks passed. Ready to run experiments.")
        sys.exit(0)
    else:
        print("Some checks failed. Fix issues before running experiments.")
        sys.exit(1)

if __name__ == "__main__":
    main()
