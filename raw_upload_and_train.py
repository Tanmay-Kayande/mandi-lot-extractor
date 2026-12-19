"""Upload the training CSV to Adaption in RAW mode and (optionally) launch AutoScientist.

Raw mode = no Adaptive Data processing: the prompt/completion rows are trained as-is (SFT).
Docs: https://docs.adaptionlabs.ai/autoscientist/run-on-non-adapted-data/

Stage 1 (default): upload data/final/train.csv, wait for ingestion, print dataset_id and the
                   base models AutoScientist offers. Does NOT start training.
Stage 2:           re-run with --dataset-id <id> --launch [--model <id>] [--max-iterations N]
                   to start AutoScientist on that dataset (uses training credits).

The API key is read from the ADAPTION_API_KEY environment variable, falling back to a
`.env` file next to this script. It is never printed.

Usage:
    python raw_upload_and_train.py data/final/train.csv
    python raw_upload_and_train.py --dataset-id <id> --launch --model <model id> --max-iterations 2
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_env_file(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines). Real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        os.environ.setdefault(key, value.strip().strip("'\""))


def get_client():
    load_env_file(HERE / ".env")
    if not os.environ.get("ADAPTION_API_KEY"):
        sys.exit("ADAPTION_API_KEY is not set (environment or .env).")
    try:
        from adaption import Adaption
    except ImportError:
        sys.exit("The Adaption SDK is not installed: pip install adaption")
    return Adaption()


def print_models(client) -> None:
    models = client.autoscientist.list_models().models
    print(f"\nAutoScientist base models ({len(models)}):")
    for m in models:
        print(
            f"  id={m.id!r}  name={m.display_name!r}  size={m.model_size}  "
            f"ctx={m.context_length}  methods={m.methods}  types={m.training_types}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="?", type=Path, help="training CSV with prompt,completion columns")
    p.add_argument("--dataset-id", help="reuse an already-uploaded dataset instead of uploading")
    p.add_argument("--launch", action="store_true", help="start AutoScientist (spends credits)")
    p.add_argument("--model", help="base model id from the list printed by stage 1")
    p.add_argument("--max-iterations", type=int, help="1-5 training cycles")
    args = p.parse_args()

    if args.launch and not args.dataset_id:
        sys.exit("--launch requires --dataset-id (upload first, then launch deliberately).")
    if not args.dataset_id and not args.csv:
        sys.exit("Give a CSV to upload, or --dataset-id.")

    client = get_client()

    dataset_id = args.dataset_id
    if not dataset_id:
        if not args.csv.is_file():
            sys.exit(f"File not found: {args.csv}")
        ds = client.datasets.upload_file(
            str(args.csv),
            processing_mode="raw",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        dataset_id = ds.dataset_id
        print(f"Uploaded {args.csv} (raw mode). dataset_id={dataset_id}")
        client.datasets.wait_for_completion(dataset_id)
        status = client.datasets.get_status(dataset_id)
        print(f"Ingestion finished: status={status.status} row_count={status.row_count}")

    print_models(client)

    if not args.launch:
        print("\nNot launched. To train:")
        print(f"  python raw_upload_and_train.py --dataset-id {dataset_id} --launch --model <id> --max-iterations 2")
        return

    kwargs: dict = {"dataset_id": dataset_id}
    if args.model:
        kwargs["model"] = args.model
    if args.max_iterations:
        kwargs["max_iterations"] = args.max_iterations
    run = client.autoscientist.create(**kwargs)
    print(f"\nLaunched AutoScientist run id={run.id} status={run.status} model={getattr(run, 'model', None)}")
    print("Poll it in the Adaption app, or wait here (Ctrl+C is safe; the run continues server-side).")
    run = client.autoscientist.wait_for_completion(run.id)
    print(f"Run ended: status={run.status} best_win_rate={run.best_win_rate}")
    if run.status == "succeeded" and run.download_available:
        out = HERE / "best-checkpoint.tgz"
        with client.autoscientist.with_streaming_response.download(run.id) as response:
            response.stream_to_file(str(out))
        print(f"Checkpoint saved to {out}")


if __name__ == "__main__":
    main()
