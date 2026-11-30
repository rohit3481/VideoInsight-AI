
import json

from core.vector_store import (
    build_timestamp_vector_store,
    get_video_retriever,
    merge_segments
)

with open("timestamp_output.json", encoding="utf-8") as f:
    data = json.load(f)

source = "test_generative_vs_agentic_ai"
title = "Generative vs Agentic AI"

vector_store, video_id = build_timestamp_vector_store(
    segments=data["segments"],
    source=source,
    video_title=title
)

stored = vector_store.get(
    where={"video_id": video_id}
)

print("\nTotal stored documents:", len(stored["ids"]))

retriever = get_video_retriever(
    vector_store, video_id, k=4
)

question = "What is the difference between generative AI and agentic AI?"

results = retriever.invoke(question)

print("\nQuestion:", question)

for i, doc in enumerate(results, 1):

    print(f"\nResult {i}")
    print("Text:", doc.page_content)
    print("Start:", doc.metadata["start"])
    print("End:", doc.metadata["end"])
    print("Video:", doc.metadata["video_title"])

    assert doc.metadata["video_id"] == video_id

vector_store, video_id = build_timestamp_vector_store(
    segments=data["segments"],
    source=source,
    video_title=title
)

stored_again = vector_store.get(
    where={"video_id": video_id}
)

expected_chunks = len(merge_segments(data["segments"]))

print("\nDocuments before re-indexing:", len(stored["ids"]))
print("Documents after re-indexing:", len(stored_again["ids"]))

assert len(stored_again["ids"]) == len(stored["ids"])
assert len(stored_again["ids"]) == expected_chunks

print("\nDuplicate prevention test PASSED!")
print("Retrieved video ID check PASSED!")
