"""Optional sentence-transformers fine-tuning from anchor/positive JSONL pairs.

This is a reproducible starter workflow, not a claim that a model was trained.
Run with: pip install -e '.[embeddings]' and python scripts/finetune_embeddings.py
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/training/pairs.jsonl")
    parser.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output", default="artifacts/fine-tuned-embedding-model")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    try:
        from sentence_transformers import SentenceTransformer, InputExample, losses
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise SystemExit("Install training dependencies: pip install -e '.[embeddings]' torch") from exc

    pairs = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not pairs:
        raise SystemExit("Training data is empty")
    examples = [InputExample(texts=[row["anchor"], row["positive"]]) for row in pairs]
    model = SentenceTransformer(args.base_model)
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)
    loss = losses.MultipleNegativesRankingLoss(model)
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=args.epochs,
        output_path=args.output,
        show_progress_bar=True,
    )
    print(f"Saved fine-tuned model to {args.output}")


if __name__ == "__main__":
    main()
