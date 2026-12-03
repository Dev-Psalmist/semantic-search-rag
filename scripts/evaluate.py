import argparse
import json

from dotenv import load_dotenv

from rag_search.evaluation import evaluate


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate retrieval against labelled query data")
    parser.add_argument("--index", default="data/index")
    parser.add_argument("--dataset", default="data/evaluation/queries.json")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", default="artifacts/evaluation.json")
    args = parser.parse_args()
    result = evaluate(args.index, args.dataset, args.k)
    print(json.dumps(result, indent=2))
    from pathlib import Path
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
