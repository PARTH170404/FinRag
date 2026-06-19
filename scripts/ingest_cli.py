"""
scripts/ingest_cli.py — Command-line document ingestion tool.

Usage:
    python scripts/ingest_cli.py --file path/to/report.pdf
    python scripts/ingest_cli.py --dir path/to/docs/
    python scripts/ingest_cli.py --file report.pdf --chunk-size 256 --overlap 32
"""
import argparse
import sys
from pathlib import Path

# Make sure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.ingester import ingest_file
from app.core.vector_store import vector_store


def process_file(path: Path, chunk_size: int, overlap: int) -> None:
    print(f"\n→ Processing: {path.name}")
    chunks = ingest_file(path)
    n = vector_store.insert_chunks(chunks)
    print(f"  ✅ Inserted {n} chunks from '{path.name}'")


def main():
    parser = argparse.ArgumentParser(description="FinRAG document ingestion CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=str, help="Path to a single PDF or TXT file")
    group.add_argument("--dir",  type=str, help="Path to a folder of documents")
    parser.add_argument("--chunk-size", type=int, default=512, help="Chunk size (default: 512)")
    parser.add_argument("--overlap",    type=int, default=64,  help="Chunk overlap (default: 64)")
    args = parser.parse_args()

    if args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"❌ File not found: {path}")
            sys.exit(1)
        process_file(path, args.chunk_size, args.overlap)

    elif args.dir:
        folder = Path(args.dir)
        if not folder.is_dir():
            print(f"❌ Not a directory: {folder}")
            sys.exit(1)
        files = list(folder.glob("*.pdf")) + list(folder.glob("*.txt")) + list(folder.glob("*.md"))
        if not files:
            print(f"⚠️  No PDF/TXT/MD files found in {folder}")
            sys.exit(0)
        print(f"Found {len(files)} file(s) in '{folder}'")
        for f in files:
            process_file(f, args.chunk_size, args.overlap)

    stats = vector_store.collection_stats()
    print(f"\n📊 Knowledge base now contains {stats['num_entities']} total chunks.")


if __name__ == "__main__":
    main()
