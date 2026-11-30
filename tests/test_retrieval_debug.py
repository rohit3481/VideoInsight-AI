
import json

from dotenv import load_dotenv

load_dotenv()

from core.vector_store import build_timestamp_vector_store
from core.rag_engine import ask_with_citations, format_timestamp


with open(
    "timestamp_output.json",
    "r",
    encoding="utf-8"
) as file:

    data = json.load(file)


vector_store, video_id = build_timestamp_vector_store(
    segments=data["segments"],
    source="test_generative_vs_agentic_ai",
    video_title="Generative vs Agentic AI"
)


question = "What examples of agentic AI are mentioned?"


# Compare different Top-K values

for k in [4, 6, 8, 10]:

    print("\n" + "=" * 70)
    print(f"TOP-K = {k}")

    results = vector_store.similarity_search_with_score(
        question,
        k=k,
        filter={"video_id": video_id}
    )

    for i, (doc, score) in enumerate(results, 1):

        print(f"\nCHUNK {i}")
        print(f"Distance score: {score:.4f}")

        print(
            "Timestamp:",
            format_timestamp(doc.metadata["start"]),
            "-",
            format_timestamp(doc.metadata["end"])
        )

        print("TEXT:", doc.page_content)

    result = ask_with_citations(
        vector_store=vector_store,
        video_id=video_id,
        question=question,
        k=k
    )

    print("\nFINAL ANSWER:")
    print(result["answer"])

    print("\nCITED SOURCES:")

    for source in result["sources"]:

        print(
            source["source_id"],
            source["timestamp"]
        )

    print(
        "Total cited sources:",
        len(result["sources"])
    )
