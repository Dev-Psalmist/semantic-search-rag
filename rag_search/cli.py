import argparse
import json
import sys

from dotenv import load_dotenv

from rag_search.pipeline import ask, ingest


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Local semantic search and RAG demo")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser("ingest", help="Chunk, embed and index a document folder")
    ingest_parser.add_argument("--source", default="data/documents")
    ingest_parser.add_argument("--index", default="data/index")
    query_parser = commands.add_parser("query", help="Retrieve context and optionally generate an answer")
    query_parser.add_argument("question")
    query_parser.add_argument("--index", default="data/index")
    query_parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    try:
        if args.command == "ingest":
            count = ingest(args.source, args.index)
            print(f"Indexed {count} chunks into {args.index}")
        else:
            answer, results = ask(args.question, args.index, args.top_k)
            print("\nAnswer\n------\n" + answer)
            print("\nRetrieved documents\n-------------------")
            for result in results:
                print(json.dumps({
                    "id": result.document.id, "source": result.document.source,
                    "score": round(result.score, 4), "text": result.document.text,
                }, ensure_ascii=False))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
