
import json
import time

from dotenv import load_dotenv

load_dotenv()

from core.vector_store import build_timestamp_vector_store
from core.conversational_rag import ask_conversational_question


# =====================================
# LOAD EXISTING TRANSCRIPT
# =====================================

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


# =====================================
# CONVERSATION TEST
# =====================================

history = []

test_cases = [
    (
        "What is agentic AI according to this video?",
        "rag"
    ),
    (
        "What examples of it are mentioned?",
        "rag"
    ),
    (
        "Explain the conference planning example in more detail.",
        "rag"
    ),
    (
        "What was my first question?",
        "memory"
    ),
    (
        "What was my previous question?",
        "memory"
    ),
    (
        "What was India's GDP in 2024?",
        "rag"
    )
]

latencies = []
passed = 0


# =====================================
# RUN SEQUENTIAL CONVERSATION
# =====================================

for i, (question, expected_route) in enumerate(
    test_cases, 1
):

    print("\n" + "=" * 70)
    print(f"TEST {i}")
    print("QUESTION:", question)

    start_time = time.perf_counter()

    result = ask_conversational_question(
        vector_store=vector_store,
        video_id=video_id,
        question=question,
        history=history,
        k=6
    )

    latency = time.perf_counter() - start_time

    latencies.append(latency)

    print("\nEXPECTED ROUTE:", expected_route)
    print("ACTUAL ROUTE:", result["route"])

    print(
        "REWRITTEN QUESTION:",
        result["rewritten_question"]
    )

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCE EVIDENCE:")

    for source in result["sources"]:

        print(
            source["source_id"],
            source["timestamp"]
        )

        assert source["video_id"] == video_id

    print(
        "\nRETRIEVED CHUNKS:",
        result["retrieved_count"]
    )

    print(f"RESPONSE TIME: {latency:.2f}s")

    success = result["route"] == expected_route

    if i == 4:

        success = success and (
            test_cases[0][0] in result["answer"]
        )

    if i == 5:

        success = success and (
            test_cases[3][0] in result["answer"]
        )

    if i == 6:

        success = success and (
            result["answer"] ==
            "I could not find this information "
            "in the video transcript."
        )

    if expected_route == "memory":

        success = success and (
            result["retrieved_count"] == 0
            and not result["sources"]
        )

    if i <= 3:

        success = success and bool(
            result["sources"]
        )

    if success:

        passed += 1
        print("TEST RESULT: PASSED")

    else:

        print("TEST RESULT: FAILED")

    # Update history only after processing.
    history.append({
        "role": "user",
        "content": question
    })

    history.append({
        "role": "assistant",
        "content": result["answer"]
    })


# =====================================
# FINAL RESULTS
# =====================================

print("\n" + "=" * 70)
print("FINAL CONVERSATIONAL RAG RESULTS")

print(f"Tests passed: {passed}/{len(test_cases)}")

print(
    f"Average response time: "
    f"{sum(latencies) / len(latencies):.2f}s"
)

print("Total conversation messages:", len(history))

print("=" * 70)
