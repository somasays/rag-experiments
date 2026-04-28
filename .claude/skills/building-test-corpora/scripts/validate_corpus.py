#!/usr/bin/env python3
"""
Validate corpus directories.

Usage:
    python scripts/validate_corpus.py data/clean data/mixed data/messy

Expected output on success:
    clean: 50 files, ~45K tokens
    mixed: 70 files, ~65K tokens
    messy: 70 files, ~60K tokens
    All corpora valid.
"""

import sys
from pathlib import Path

def estimate_tokens(text: str) -> int:
    """Rough token estimate: words * 1.3"""
    return int(len(text.split()) * 1.3)

def validate_corpus(corpus_dir: Path) -> tuple[bool, str]:
    if not corpus_dir.exists():
        return False, f"Directory not found: {corpus_dir}"
    
    files = list(corpus_dir.glob("*"))
    if not files:
        return False, f"No files in {corpus_dir}"
    
    total_tokens = 0
    for f in files:
        if f.is_file():
            try:
                content = f.read_text(encoding="utf-8")
                total_tokens += estimate_tokens(content)
            except Exception:
                pass
    
    return True, f"{len(files)} files, ~{total_tokens // 1000}K tokens"

def main():
    if len(sys.argv) < 2:
        print("Usage: python validate_corpus.py <corpus_dir> [corpus_dir2] ...")
        sys.exit(1)
    
    corpus_dirs = [Path(p) for p in sys.argv[1:]]
    all_valid = True
    
    for corpus_dir in corpus_dirs:
        valid, message = validate_corpus(corpus_dir)
        status = "✓" if valid else "✗"
        print(f"{status} {corpus_dir.name}: {message}")
        if not valid:
            all_valid = False
    
    print()
    if all_valid:
        print("All corpora valid.")
        sys.exit(0)
    else:
        print("Some corpora invalid.")
        sys.exit(1)

if __name__ == "__main__":
    main()
