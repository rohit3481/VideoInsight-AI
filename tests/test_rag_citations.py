
import json
from dotenv import load_dotenv

load_dotenv()

from core.vector_store import build_timestamp_vector_store
from core.rag_engine import ask_with_citations

with open("timestamp_output.json", encoding="utf-8") as f:
    data = json.load(f)

vector_store, video_id = build_timestamp_vector_store(
    segments=data["segments"],
    source="test_generative_vs_agentic_ai",
    video_title="Generative vs Agentic AI"
)

questions = [
    "What is the difference between generative AI and agentic AI?",
    "What examples of generative AI are mentioned?",
    "What was India's GDP in 2024 according to this video?"
]

for question in questions:

    print("\n" + "=" * 60)
    print("QUESTION:", question)

    result = ask_with_citations(
        vector_store,
        video_id,
        question,
        k=6
    )

    print("\nANSWER:")
    print(result["answer"])

    print("\nRETRIEVED DOCUMENTS:")
    print(result["retrieved_count"])

    print("\nCITED SOURCES:")

    for source in result["sources"]:

        print(
            f"\n[{source['source_id']}] "
            f"{source['timestamp']}"
        )

        print("Video:", source["video_title"])
        print("Evidence:", source["text"])

    if not result["sources"]:
        print("No sources cited.")
