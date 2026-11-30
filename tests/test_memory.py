
from dotenv import load_dotenv

load_dotenv()

from core.memory import (
    process_question,
    get_recent_history
)


# =====================================
# SAMPLE CONVERSATION
# =====================================

history = [
    {
        "role": "user",
        "content": "What is agentic AI?"
    },
    {
        "role": "assistant",
        "content": (
            "Agentic AI is a proactive system "
            "that pursues goals through a series "
            "of actions."
        )
    },
    {
        "role": "user",
        "content": "Give me an example of agentic AI."
    },
    {
        "role": "assistant",
        "content": (
            "One example is an AI agent that "
            "organizes a conference by researching "
            "venues and checking availability."
        )
    }
]


# =====================================
# MEMORY TEST CASES
# =====================================

test_cases = [
    {
        "question": "What examples of it are mentioned?",
        "expected_route": "rag"
    },
    {
        "question": "Explain the conference example in more detail.",
        "expected_route": "rag"
    },
    {
        "question": "Explain the second example.",
        "expected_route": "clarification"
    },
    {
        "question": "What was my first question?",
        "expected_route": "memory"
    },
    {
        "question": "What was my previous question?",
        "expected_route": "memory"
    },
    {
        "question": "What was India's GDP in 2024?",
        "expected_route": "rag"
    }
]


# =====================================
# RUN TESTS
# =====================================

passed = 0

for i, test in enumerate(test_cases, 1):

    print("\n" + "=" * 60)

    print(f"TEST {i}")
    print("QUESTION:", test["question"])

    result = process_question(
        test["question"],
        history
    )

    print("EXPECTED ROUTE:", test["expected_route"])
    print("ACTUAL ROUTE:", result["route"])

    print(
        "OUTPUT:",
        result.get("answer")
        or result.get("question")
    )

    if result["route"] == test["expected_route"]:

        print("ROUTING RESULT: PASSED")
        passed += 1

    else:

        print("ROUTING RESULT: FAILED")


# =====================================
# SLIDING WINDOW TEST
# =====================================

long_history = []

for i in range(10):

    long_history.append({
        "role": "user",
        "content": f"Question {i + 1}"
    })

    long_history.append({
        "role": "assistant",
        "content": f"Answer {i + 1}"
    })

recent = get_recent_history(long_history)

assert len(recent) == 10
assert recent[0]["content"] == "Question 6"
assert recent[-1]["content"] == "Answer 10"

print("\n" + "=" * 60)

print("SLIDING WINDOW TEST")

print("Original messages:", len(long_history))
print("Retained messages:", len(recent))
print("Sliding window: PASSED")

print("\n" + "=" * 60)

print("FINAL TEST RESULTS")

print(f"Routing tests passed: {passed}/{len(test_cases)}")

print("Sliding window test: PASSED")
