
import json

from core.vector_store import (
    build_timestamp_vector_store,
    get_video_retriever
)

# Load our real video transcript
with open("timestamp_output.json", encoding="utf-8") as f:
    data = json.load(f)

# Video A: Real transcript
store, video_a = build_timestamp_vector_store(
    segments=data["segments"],
    source="test_generative_vs_agentic_ai",
    video_title="Generative vs Agentic AI"
)

# Video B: Synthetic transcript for isolation testing
video_b_segments = [
    {
        "start": 0.0,
        "end": 15.0,
        "text": (
            "Linear regression is a supervised machine "
            "learning algorithm used to predict "
            "continuous numerical values."
        ),
        "timestamp_type": "synthetic_test"
    },
    {
        "start": 15.0,
        "end": 30.0,
        "text": (
            "Mean squared error measures the average "
            "squared difference between actual "
            "and predicted values."
        ),
        "timestamp_type": "synthetic_test"
    },
    {
        "start": 30.0,
        "end": 45.0,
        "text": (
            "Gradient descent minimizes the loss "
            "function by iteratively updating "
            "model parameters."
        ),
        "timestamp_type": "synthetic_test"
    }
]

store, video_b = build_timestamp_vector_store(
    segments=video_b_segments,
    source="test_synthetic_machine_learning",
    video_title="Machine Learning Test"
)

assert video_a != video_b

print("\nUnique video IDs: PASSED")

# Check both videos exist in the same database
for video_id in [video_a, video_b]:

    stored = store.get(
        where={"video_id": video_id}
    )

    assert len(stored["ids"]) > 0

    print(
        f"Stored documents: {len(stored['ids'])}"
    )

# Test retrieval isolation
questions = [
    "What is generative AI?",
    "What is linear regression?",
    "Explain gradient descent."
]

for video_id in [video_a, video_b]:

    retriever = get_video_retriever(
        store, video_id, k=4
    )

    for question in questions:

        results = retriever.invoke(question)

        assert results, "No documents retrieved"

        for doc in results:

            assert doc.metadata["video_id"] == video_id

        print("\nQuestion:", question)
        print("Selected video:", results[0].metadata["video_title"])
        print("Retrieved documents:", len(results))
        print("Video isolation: PASSED")

# Remove synthetic test documents
synthetic_docs = store.get(
    where={"video_id": video_b}
)

store.delete(ids=synthetic_docs["ids"])

print("\nSynthetic test documents removed.")
print("\nALL MULTI-VIDEO ISOLATION TESTS PASSED!")
