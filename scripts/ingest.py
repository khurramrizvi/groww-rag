"""Run the offline ingestion phases.

    python -m scripts.ingest --phase 1 [--only hdfc-elss hdfc-mid-cap]
    python -m scripts.ingest --phase all
"""

import argparse


def phase1(args):
    from rag.phase1_loading import run_loading

    print("== Phase 1: Loading ==")
    manifest = run_loading(args.only)
    bad = [k for k, v in manifest.items() if v["status"] != "ok"]
    print(f"\n{len(manifest) - len(bad)}/{len(manifest)} ok" + (f"; failed: {bad}" if bad else ""))


def phase2(args):
    from rag.phase2_chunking import run_chunking

    print("== Phase 2: Chunking ==")
    run_chunking()


def phase3(args):
    from rag.phase3_embedding import run_embedding

    print("== Phase 3: Embedding ==")
    run_embedding(rebuild=args.rebuild)


PHASES = {"1": phase1, "2": phase2, "3": phase3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=[*PHASES, "all"])
    ap.add_argument("--only", nargs="*", help="limit to these source ids")
    ap.add_argument("--rebuild", action="store_true", help="phase 3: drop and rebuild the collection")
    args = ap.parse_args()
    for key in PHASES if args.phase == "all" else [args.phase]:
        PHASES[key](args)


if __name__ == "__main__":
    main()
