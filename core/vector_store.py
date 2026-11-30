
import hashlib
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"

TIMESTAMP_DB_DIR = "video_vector_db"
TIMESTAMP_COLLECTION = "video_transcripts"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# =====================================
# EMBEDDING MODEL
# =====================================

@lru_cache(maxsize=1)
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )


# =====================================
# ORIGINAL VECTOR STORE
# =====================================

def build_vector_store(transcript: str):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(transcript)

    docs = [
        Document(
            page_content=chunk,
            metadata={"chunk_index": i}
        )
        for i, chunk in enumerate(chunks)
    ]

    return Chroma.from_documents(
        documents=docs,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR
    )


def load_vector_store():

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR
    )


def get_retriever(vector_store, k=4):

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )


# =====================================
# VIDEO IDENTIFICATION
# =====================================

def generate_video_id(source):

    return hashlib.sha256(
        source.strip().encode("utf-8")
    ).hexdigest()


# =====================================
# TIMESTAMP-AWARE CHUNKING
# =====================================

def merge_segments(segments, chunk_size=500):

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    segments = [
        segment for segment in segments
        if segment["text"].strip()
    ]

    merged_chunks = []
    i = 0

    while i < len(segments):

        group = []
        text_length = 0
        j = i

        while j < len(segments):

            segment = segments[j]
            text = segment["text"].strip()

            added_length = len(text) + (1 if group else 0)

            if group and text_length + added_length > chunk_size:
                break

            group.append(segment)
            text_length += added_length
            j += 1

        merged_chunks.append({
            "text": " ".join(
                s["text"].strip() for s in group
            ),
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "timestamp_type": group[0]["timestamp_type"]
        })

        if j >= len(segments):
            break

        # Preserve one segment as overlap.
        # Always move forward to avoid infinite loops.
        i = max(i + 1, j - 1)

    return merged_chunks


# =====================================
# DOCUMENT CREATION
# =====================================

def create_timestamp_documents(
    segments,
    video_id,
    video_title,
    source
):

    chunks = merge_segments(segments)

    documents = []

    for i, chunk in enumerate(chunks):

        documents.append(
            Document(
                page_content=chunk["text"],
                metadata={
                    "video_id": video_id,
                    "video_title": video_title,
                    "source": source,
                    "chunk_index": i,
                    "start": float(chunk["start"]),
                    "end": float(chunk["end"]),
                    "timestamp_type": chunk["timestamp_type"]
                }
            )
        )

    return documents


# =====================================
# TIMESTAMP VECTOR DATABASE
# =====================================

def build_timestamp_vector_store(
    segments,
    source,
    video_title
):

    video_id = generate_video_id(source)

    vector_store = Chroma(
        collection_name=TIMESTAMP_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=TIMESTAMP_DB_DIR
    )

    documents = create_timestamp_documents(
        segments,
        video_id,
        video_title,
        source
    )

    if not documents:
        raise ValueError("No transcript segments found.")

    existing = vector_store.get(
        where={"video_id": video_id}
    )

    if existing["ids"]:
        vector_store.delete(ids=existing["ids"])

    ids = [
        f"{video_id}_{doc.metadata['chunk_index']}"
        for doc in documents
    ]

    vector_store.add_documents(
        documents=documents,
        ids=ids
    )

    print(f"Original segments: {len(segments)}")
    print(f"Indexed merged chunks: {len(documents)}")
    print(f"Video ID: {video_id}")

    return vector_store, video_id


# =====================================
# VIDEO-SPECIFIC RETRIEVAL
# =====================================

def get_video_retriever(vector_store, video_id, k=4):

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k,
            "filter": {"video_id": video_id}
        }
    )
