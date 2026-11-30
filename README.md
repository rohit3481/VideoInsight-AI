# VideoInsight AI — Conversational Video Intelligence using RAG
[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://videoinsight-ai-cddjesmbnnyljginvnyxop.streamlit.app/)
## Project Overview

VideoInsight AI is an AI-powered multimedia intelligence application that transforms unstructured video and audio content into searchable knowledge using Retrieval-Augmented Generation (RAG).

The system integrates multilingual speech recognition, semantic search, vector databases and Large Language Models (LLMs) to enable contextual conversations, automated summarization and evidence-based question answering with timestamped citations.

## Key Features

- **Multilingual Transcription:** Processes English, Hindi and Hinglish video content using Whisper.
- **AI Summarization:** Generates video summaries and extracts important insights.
- **Semantic Search:** Retrieves relevant transcript segments using 384-dimensional vector embeddings.
- **Multi-Video Intelligence:** Maintains independent video contexts through metadata-based filtering.
- **Conversational Memory:** Resolves contextual references and understands follow-up questions.
- **Adaptive Retrieval:** Dynamically expands retrieval from Top-6 to Top-10 chunks when initial evidence is insufficient.
- **Timestamp-Based Citations:** Provides traceable transcript evidence for generated answers.
- **Hallucination Mitigation:** Uses context-grounded prompting, citation validation and out-of-context refusal.
- **Interactive Dashboard:** Streamlit interface supporting YouTube URLs and local multimedia files.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM Framework | LangChain |
| Large Language Model | GPT-OSS 20B |
| LLM Inference | Groq |
| Speech Recognition | Whisper Small |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Audio Processing | FFmpeg, Pydub, yt-dlp |
| User Interface | Streamlit |

## System Architecture

```text
Video / Audio Input
        ↓
Audio Extraction & Preprocessing
        ↓
Multilingual Whisper Transcription
        ↓
Timestamp-Aware Chunking
        ↓
MiniLM Embeddings
        ↓
ChromaDB Vector Store
        ↓
Conversational Query Rewriting
        ↓
Video-Specific Semantic Search
        ↓
Adaptive Top-K Retrieval
        ↓
LLM Answer Generation
        ↓
Citation Validation
        ↓
Context-Grounded Response
```

## Technical Highlights

### Timestamp-Aware Retrieval

Combines consecutive transcript segments into overlapping chunks while preserving timestamps and video metadata, improving contextual continuity and source traceability.

### Multi-Video Context Isolation

Uses SHA-256-based video identifiers and metadata filtering to maintain independent retrieval contexts and prevent duplicate indexing for the same video identity.

### Conversational RAG

Implements sliding-window conversational memory and LLM-based query rewriting to resolve contextual references and support multi-turn conversations.

### Adaptive Retrieval

Expands retrieval depth from six to ten chunks when the initial response is refused, allowing the system to access additional relevant evidence.

### Evidence-Based Generation

Combines grounded prompting and citation identifier validation to reduce unsupported responses and improve answer transparency.

## Performance Evaluation

| Evaluation Metric | Observed Result |
|---|---:|
| Conversational Integration Tests | 6/6 Passed |
| Multi-Video Isolation Tests | 6/6 Passed |
| Average Response Time | 2.90 seconds |
| Original Transcript Segments | 60 |
| Indexed Transcript Chunks | 15 |
| Reduction in Indexed Documents | 75% |

Adaptive retrieval successfully recovered relevant evidence in a test scenario where initial retrieval was insufficient. Direct conversation recall also eliminated unnecessary LLM and vector retrieval calls for supported recall questions.

Results are based on controlled integration tests and do not represent overall RAG accuracy. Citation validation verifies source identifiers rather than complete semantic correctness.

## Applications

- Educational video analysis
- Automated lecture summarization
- Research and knowledge discovery
- Meeting intelligence
- Technical training and documentation

## Developer

**Rohit Singh**

B.Tech — Electrical and Electronics Engineering  
National Institute of Technology Karnataka (NITK), Surathkal
