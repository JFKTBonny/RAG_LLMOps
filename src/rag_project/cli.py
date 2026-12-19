"""Command-line interface: ``rag ingest | ask | chat | eval | serve``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import get_settings
from .logging_utils import setup_logging


def _pipeline():
    from .pipeline import RAGPipeline

    return RAGPipeline(get_settings())


def cmd_ingest(args: argparse.Namespace) -> int:
    report = _pipeline().ingest(rebuild=args.rebuild)
    print(f"added={len(report.added)} updated={len(report.updated)} unchanged={len(report.unchanged)} "
          f"removed={len(report.removed)} skipped={len(report.skipped)} "
          f"chunks_written={report.chunks_written} total_chunks={report.total_chunks}")
    return 0


def _print_answer(answer, as_json: bool) -> None:
    if as_json:
        print(json.dumps(answer.to_dict(), indent=2))
        return
    print(f"\n{answer.answer}\n")
    for i, src in enumerate(answer.sources, 1):
        print(f"  [{i}] {src.citation}  (score {src.score:.2f})")
    extra = f" | faithfulness {answer.faithfulness:.2f}" if answer.faithfulness is not None else ""
    print(f"\n  {answer.timings_ms.get('total', 0):.0f} ms | prompt {answer.prompt_version}{extra}")


def cmd_ask(args: argparse.Namespace) -> int:
    from .llm import LLMUnavailableError

    try:
        answer = _pipeline().ask(" ".join(args.question), faithfulness=args.judge or None)
    except (ValueError, LLMUnavailableError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print_answer(answer, args.json)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from .llm import LLMUnavailableError

    pipeline = _pipeline()
    if pipeline.store.count() == 0:
        print("Index is empty, run `rag ingest` first.", file=sys.stderr)
        return 1
    print("Ask a question (or 'quit').")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower().rstrip(".!") in {"quit", "exit", "bye", "goodbye", "thanks"}:
            return 0
        if not question:
            continue
        try:
            _print_answer(pipeline.ask(question, faithfulness=args.judge or None), as_json=False)
        except (ValueError, LLMUnavailableError) as exc:
            print(f"error: {exc}", file=sys.stderr)


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluation import evaluate, load_dataset, save_report

    settings = get_settings()
    cases = load_dataset(Path(args.dataset or settings.eval_dataset))
    report = evaluate(_pipeline(), cases, retrieval_only=args.retrieval_only, judge=args.judge)
    path = save_report(report, settings.eval_reports_dir)

    for row in report["results"]:
        if row["answerable"]:
            ok = row["hit"] and row.get("answer_correct", True)
            detail = f"rank={row['rank']}" + (f" answer={'ok' if row['answer_correct'] else 'WRONG'}"
                                              if "answer_correct" in row else "")
        else:
            ok = row["declined"]
            detail = "declined" if ok else "ANSWERED (should decline)"
        print(f"  {'✓' if ok else '✗'} {row['id']:<30} {detail}")
    print("\nMetrics:")
    for name, value in report["metrics"].items():
        print(f"  {name:<18} {value}")
    print(f"\nReport: {path}")

    hit_rate = report["metrics"]["hit_rate"] or 0.0
    if hit_rate < settings.eval_min_hit_rate:
        print(f"FAIL: hit_rate {hit_rate} < required {settings.eval_min_hit_rate}", file=sys.stderr)
        return 1
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("rag_project.api:app", host=args.host, port=args.port, log_config=None)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="TechCorp RAG service")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="Index documents from the data directory (incremental)")
    p.add_argument("--rebuild", action="store_true", help="Drop the index and re-embed everything")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="Ask one question")
    p.add_argument("question", nargs="+")
    p.add_argument("--json", action="store_true", help="Print the full response as JSON")
    p.add_argument("--judge", action="store_true", help="Also score faithfulness with the LLM")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="Interactive question loop")
    p.add_argument("--judge", action="store_true")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("eval", help="Evaluate against the golden dataset")
    p.add_argument("--retrieval-only", action="store_true", help="Skip the LLM: retrieval metrics only (CI)")
    p.add_argument("--judge", action="store_true", help="Add LLM-judge faithfulness scores")
    p.add_argument("--dataset", help="Path to a JSONL dataset (default: settings.eval_dataset)")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("serve", help="Run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
