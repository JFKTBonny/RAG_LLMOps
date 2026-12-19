# rag_08_full_pipeline.py — Complete production-style RAG pipeline
#
# Lessons 1-7 built each piece by hand. This lesson uses the `rag_project`
# package, which puts them together the way a production service does:
#   - documents in data/ are indexed once into a persistent Chroma store
#     (re-running only re-embeds files that changed)
#   - hybrid retrieval (dense + BM25) fused with Reciprocal Rank Fusion
#   - cross-encoder reranking with a relevance threshold
#   - a versioned prompt that answers with citations, or declines
#
# The same pipeline is available as `rag chat`, `rag ask`, and `rag serve` (HTTP API).

from rag_project import RAGPipeline, get_settings
from rag_project.logging_utils import setup_logging

setup_logging("WARNING")

print("═" * 60)
print("  TECHCORP RAG ASSISTANT — Powered by Local AI")
print("═" * 60)

pipeline = RAGPipeline(get_settings())
report = pipeline.ingest()
print(f"\nKnowledge base ready: {report.total_chunks} chunks "
      f"({len(report.added) + len(report.updated)} documents indexed, {len(report.unchanged)} unchanged).")
print("Type 'quit' to exit, 'debug' before your question to see retrieved chunks.\n")

EXIT_COMMANDS = {"quit", "exit", "bye", "goodbye", "that is all", "thanks"}

while True:
    user_input = input("You: ").strip()

    if not user_input:
        continue

    if user_input.lower().rstrip(".!") in EXIT_COMMANDS:
        print("Goodbye!")
        break

    debug_mode = False
    if user_input.lower().startswith("debug "):
        debug_mode = True
        user_input = user_input[6:]

    print("Thinking...")
    answer = pipeline.ask(user_input)

    print(f"\nAssistant: {answer.answer}")
    for i, source in enumerate(answer.sources, 1):
        print(f"  [{i}] {source.citation}")

    if debug_mode:
        print(f"\nTimings (ms): {answer.timings_ms}")
        print("Retrieved chunks:")
        for i, chunk in enumerate(answer.sources, 1):
            print(f"  {i}. (rerank score {chunk.score:.2f}) {chunk.text[:100]}...")

    print()
