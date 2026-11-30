
from core.memory import process_question
from core.rag_engine import ask_with_citations, REFUSAL


# =====================================
# RETRIEVAL CONFIGURATION
# =====================================

DEFAULT_TOP_K = 6
FALLBACK_TOP_K = 10


# =====================================
# ADAPTIVE RETRIEVAL
# =====================================

def adaptive_retrieval(
    vector_store,
    video_id,
    question,
    k=DEFAULT_TOP_K
):

    print(f"\nInitial retrieval: Top-K = {k}")

    result = ask_with_citations(
        vector_store=vector_store,
        video_id=video_id,
        question=question,
        k=k
    )

    result["fallback_used"] = False
    result["final_top_k"] = k

    # Expand retrieval if the initial
    # answer could not be grounded.

    if (
        result["answer"] == REFUSAL
        and k < FALLBACK_TOP_K
    ):

        print("\nAdaptive retrieval activated.")
        print(
            f"Expanding Top-K from "
            f"{k} to {FALLBACK_TOP_K}"
        )

        result = ask_with_citations(
            vector_store=vector_store,
            video_id=video_id,
            question=question,
            k=FALLBACK_TOP_K
        )

        result["fallback_used"] = True
        result["final_top_k"] = FALLBACK_TOP_K

    return result


# =====================================
# CONVERSATIONAL RAG PIPELINE
# =====================================

def ask_conversational_question(
    vector_store,
    video_id,
    question,
    history,
    k=DEFAULT_TOP_K
):

    routing = process_question(
        question,
        history
    )

    route = routing["route"]

    # Handle direct memory questions.

    if route == "memory":

        return {
            "answer": routing["answer"],
            "sources": [],
            "retrieved_count": 0,
            "route": "memory",
            "original_question": question,
            "rewritten_question": None,
            "fallback_used": False,
            "final_top_k": 0
        }

    # Handle ambiguous follow-ups.

    if route == "clarification":

        return {
            "answer": routing["question"],
            "sources": [],
            "retrieved_count": 0,
            "route": "clarification",
            "original_question": question,
            "rewritten_question": None,
            "fallback_used": False,
            "final_top_k": 0
        }

    # Resolve the standalone question.

    rewritten_question = routing["question"]

    print("\nCONVERSATIONAL RAG")
    print("Original question:", question)
    print("Rewritten question:", rewritten_question)

    # Retrieve evidence with fallback.

    result = adaptive_retrieval(
        vector_store=vector_store,
        video_id=video_id,
        question=rewritten_question,
        k=k
    )

    result["route"] = "rag"

    result["original_question"] = question

    result["rewritten_question"] = (
        rewritten_question
    )

    return result
