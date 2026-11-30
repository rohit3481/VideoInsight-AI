
import os
import time
import hashlib
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input
from core import transcriber

from core.summarizer import summarize, generate_title

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions
)

from core.vector_store import build_timestamp_vector_store
from core.rag_engine import format_timestamp

from core.conversational_rag import (
    ask_conversational_question
)


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="VideoInsight AI",
    page_icon="ðŸŽ¬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero-title {
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: -1.5px;
    background: linear-gradient(
        90deg, #6366f1, #06b6d4
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    font-size: 1rem;
    opacity: 0.75;
    margin-bottom: 1.5rem;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 12px;
    padding: 15px;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128,128,128,0.2);
}

</style>
""", unsafe_allow_html=True)


# =====================================
# SESSION STATE
# =====================================

defaults = {
    "videos": {},
    "chat_histories": {},
    "active_video": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =====================================
# HELPER FUNCTIONS
# =====================================

def save_uploaded_file(uploaded_file):

    content = uploaded_file.getvalue()

    file_hash = hashlib.sha256(
        content
    ).hexdigest()

    upload_dir = Path("uploaded_videos") / file_hash

    upload_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = upload_dir / Path(
        uploaded_file.name
    ).name

    file_path.write_bytes(content)

    return str(file_path.resolve())


def get_source_identity(source, language):

    if os.path.isfile(source):

        hasher = hashlib.sha256()

        with open(source, "rb") as file:

            for block in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                hasher.update(block)

        identity = hasher.hexdigest()

    else:

        identity = source.strip()

    return f"{identity}|{language}"


def run_timestamp_transcription(chunks, language):

    function = getattr(
        transcriber,
        "transcribe_all_with_timestamps",
        None
    )

    if function is None:

        function = getattr(
            transcriber,
            "transcribe_with_timestamps",
            None
        )

    if function is None:

        raise RuntimeError(
            "Timestamp transcription function "
            "not found in core/transcriber.py"
        )

    result = function(chunks, language)

    if isinstance(result, dict):

        segments = result["segments"]

        transcript = (
            result.get("transcript")
            or result.get("text")
            or " ".join(
                s["text"] for s in segments
            )
        )

        duration = (
            result.get("duration")
            or result.get("total_duration")
            or result.get("duration_seconds")
            or max(
                (s["end"] for s in segments),
                default=0
            )
        )

    elif isinstance(result, list):

        segments = result

        transcript = " ".join(
            s["text"] for s in segments
        )

        duration = max(
            (s["end"] for s in segments),
            default=0
        )

    elif isinstance(result, tuple):

        if len(result) == 3:

            transcript, segments, duration = result

        elif len(result) == 2:

            transcript, segments = result

            duration = max(
                (s["end"] for s in segments),
                default=0
            )

        else:

            raise ValueError(
                "Unsupported transcription tuple."
            )

    else:

        raise ValueError(
            "Unsupported transcription result."
        )

    if not segments or not transcript.strip():

        raise ValueError(
            "No speech was detected in the video."
        )

    return transcript, segments, float(duration)


def display_sources(sources):

    if not sources:
        return

    st.markdown("**Source evidence**")

    for source in sources:

        label = (
            f"[{source['source_id']}] "
            f"{source['timestamp']}"
        )

        with st.expander(label):

            st.caption(source["video_title"])

            st.write(source["text"])

            st.caption(
                "Timestamp type: "
                + source["timestamp_type"]
            )


def create_timestamp_transcript(segments):

    lines = []

    for segment in segments:

        start = format_timestamp(
            segment["start"]
        )

        end = format_timestamp(
            segment["end"]
        )

        lines.append(
            f"[{start} - {end}] "
            f"{segment['text']}"
        )

    return "\n\n".join(lines)


# =====================================
# CHAT RESPONSE DISPLAY
# =====================================

def display_chat_details(message):

    route = message.get("route", "rag")

    if route == "memory":

        st.caption(
            "Source: Conversation memory"
        )

    elif route == "clarification":

        st.caption(
            "Clarification required"
        )

    else:

        if message.get("fallback_used", False):

            st.caption(
                "Adaptive retrieval used: "
                f"Top-K = {message.get('final_top_k', 10)}"
            )

        rewritten = message.get(
            "rewritten_question"
        )

        original = message.get(
            "original_question"
        )

        if rewritten and rewritten != original:

            with st.expander(
                "Context-aware query"
            ):

                st.write(rewritten)

        display_sources(
            message.get("sources", [])
        )

    st.caption(
        f"Response time: "
        f"{message.get('latency', 0):.2f}s"
        f" | Retrieved chunks: "
        f"{message.get('retrieved_count', 0)}"
    )


# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.title("ðŸŽ¬ VideoInsight AI")

    st.caption(
        "Evidence-based video intelligence"
    )

    st.divider()

    st.subheader("Add a video")

    input_type = st.radio(
        "Input source",
        [
            "YouTube URL",
            "Upload file",
            "Local file path"
        ]
    )

    source = ""
    uploaded_file = None

    if input_type == "YouTube URL":

        source = st.text_input(
            "YouTube URL",
            placeholder="https://youtube.com/watch?v=..."
        )

    elif input_type == "Upload file":

        uploaded_file = st.file_uploader(
            "Upload audio or video",
            type=[
                "mp4",
                "mp3",
                "wav",
                "m4a",
                "mov",
                "webm"
            ]
        )

    else:

        source = st.text_input(
            "Local file path"
        )

    language = st.selectbox(
        "Language",
        ["english", "hinglish"]
    )

    analyse_button = st.button(
        "Analyse Video",
        type="primary",
        use_container_width=True
    )

    st.divider()

    st.subheader("Video library")

    video_ids = list(
        st.session_state.videos.keys()
    )

    if video_ids:

        active = st.session_state.active_video

        index = (
            video_ids.index(active)
            if active in video_ids
            else 0
        )

        selected_video = st.selectbox(
            "Select a video",
            options=video_ids,
            index=index,
            format_func=lambda video_id: (
                st.session_state.videos[
                    video_id
                ]["title"]
            )
        )

        st.session_state.active_video = (
            selected_video
        )

        st.caption(
            f"{len(video_ids)} video(s) in this session"
        )

    else:

        st.info("No videos analysed yet.")

    st.divider()

    st.subheader("Retrieval settings")

    top_k = st.slider(
        "Initial retrieved chunks (Top-K)",
        min_value=2,
        max_value=10,
        value=6
    )

    st.caption(
        "Retrieval automatically expands to "
        "10 chunks if the initial answer is refused."
    )

    st.divider()

    st.subheader("Conversation memory")

    st.success("Conversational memory enabled")

    st.caption(
        "The last five conversation exchanges "
        "are used to understand follow-up questions."
    )

    st.caption(
        "Each video has a separate chat history. "
        "Memory lasts for the active session."
    )

    st.divider()

    st.caption("TECHNOLOGY STACK")

    st.markdown("""
- Multilingual Whisper
- MiniLM Embeddings
- ChromaDB
- LangChain
- Groq GPT-OSS 20B
- Streamlit
""")


# =====================================
# MAIN HEADER
# =====================================

st.markdown(
    '<div class="hero-title">VideoInsight AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-subtitle">'
    'Transcribe. Understand. Retrieve. Verify.'
    '</div>',
    unsafe_allow_html=True
)


# =====================================
# VIDEO PROCESSING PIPELINE
# =====================================

if analyse_button:

    try:

        if uploaded_file is not None:

            source = save_uploaded_file(
                uploaded_file
            )

        source = source.strip().strip('"')

        if not source:

            raise ValueError(
                "Please provide a video source."
            )

        if not source.startswith(
            ("https://", "http://")
        ):

            if not os.path.isfile(source):

                raise FileNotFoundError(
                    "Local file not found."
                )

        source_identity = get_source_identity(
            source, language
        )

        existing_video = next(
            (
                video_id
                for video_id, video
                in st.session_state.videos.items()
                if video["source_identity"]
                == source_identity
            ),
            None
        )

        if existing_video is not None:

            st.session_state.active_video = (
                existing_video
            )

            st.info(
                "Video already analysed. "
                "Using existing results."
            )

            st.rerun()

        start_time = time.perf_counter()

        with st.status(
            "Analysing video...",
            expanded=True
        ) as status:

            st.write("1. Processing audio")

            chunks = process_input(source)

            st.write(
                "2. Generating timestamped transcript"
            )

            transcript, segments, duration = (
                run_timestamp_transcription(
                    chunks, language
                )
            )

            st.write("3. Generating video title")

            title = generate_title(transcript)

            st.write("4. Generating summary")

            summary = summarize(transcript)

            st.write(
                "5. Extracting important insights"
            )

            action_items = extract_action_items(
                transcript
            )

            decisions = extract_key_decisions(
                transcript
            )

            questions = extract_questions(
                transcript
            )

            st.write(
                "6. Building timestamp-aware vector index"
            )

            vector_store, video_id = (
                build_timestamp_vector_store(
                    segments=segments,
                    source=source_identity,
                    video_title=title
                )
            )

            stored = vector_store.get(
                where={"video_id": video_id}
            )

            elapsed = (
                time.perf_counter() - start_time
            )

            st.session_state.videos[video_id] = {

                "title": title,
                "source": source,
                "source_identity": source_identity,
                "language": language,
                "transcript": transcript,
                "segments": segments,
                "duration": duration,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "vector_store": vector_store,
                "chunk_count": len(stored["ids"]),
                "processing_time": elapsed
            }

            st.session_state.chat_histories[
                video_id
            ] = []

            st.session_state.active_video = (
                video_id
            )

            status.update(
                label="Analysis complete!",
                state="complete",
                expanded=False
            )

        st.rerun()

    except Exception as error:

        st.error(
            f"Analysis failed: {error}"
        )


# =====================================
# VIDEO DASHBOARD
# =====================================

video_id = st.session_state.active_video

if video_id in st.session_state.videos:

    video = st.session_state.videos[video_id]

    st.header(video["title"])

    st.caption(
        f"Language: {video['language'].title()} "
        f" | Video ID: {video_id[:12]}..."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Video duration",
        format_timestamp(video["duration"])
    )

    c2.metric(
        "Transcript segments",
        len(video["segments"])
    )

    c3.metric(
        "Indexed chunks",
        video["chunk_count"]
    )

    c4.metric(
        "Processing time",
        f"{video['processing_time']:.1f}s"
    )

    st.divider()

    summary_tab, transcript_tab, insights_tab = (
        st.tabs([
            "AI Summary",
            "Timestamped Transcript",
            "Extracted Insights"
        ])
    )

    # =================================
    # SUMMARY
    # =================================

    with summary_tab:

        st.subheader("Video summary")

        st.markdown(video["summary"])

        st.download_button(
            "Download Summary",
            data=video["summary"],
            file_name="video_summary.txt",
            mime="text/plain"
        )

    # =================================
    # TRANSCRIPT
    # =================================

    with transcript_tab:

        timestamped_text = (
            create_timestamp_transcript(
                video["segments"]
            )
        )

        st.text_area(
            "Transcript with timestamps",
            value=timestamped_text,
            height=400,
            disabled=True,
            key=f"transcript_{video_id}"
        )

        st.download_button(
            "Download Timestamped Transcript",
            data=timestamped_text,
            file_name="timestamped_transcript.txt",
            mime="text/plain"
        )

    # =================================
    # EXTRACTED INSIGHTS
    # =================================

    with insights_tab:

        st.caption(
            "AI-generated extraction. "
            "Verify important details against "
            "the transcript."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.subheader("Action items")

            st.write(video["action_items"])

        with col2:

            st.subheader("Key decisions")

            st.write(video["key_decisions"])

        with col3:

            st.subheader("Open questions")

            st.write(video["open_questions"])

    st.divider()

    # =================================
    # CONVERSATIONAL RAG CHAT
    # =================================

    st.subheader("Ask your video")

    st.caption(
        "Ask questions, continue conversations "
        "and verify answers using timestamped "
        "transcript evidence."
    )

    history = st.session_state.chat_histories[
        video_id
    ]

    chat_col1, chat_col2 = st.columns([3, 1])

    with chat_col1:

        st.caption(
            f"Conversation messages: {len(history)}"
        )

    with chat_col2:

        if st.button(
            "Clear Chat",
            key=f"clear_{video_id}"
        ):

            st.session_state.chat_histories[
                video_id
            ] = []

            st.rerun()

    # Display previous conversation.

    for message in history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                display_chat_details(message)

    # Accept a new question.

    question = st.chat_input(
        "Ask a question about this video..."
    )

    if question and question.strip():

        question = question.strip()

        # Capture previous conversation before
        # adding the current user question.

        previous_history = history.copy()

        history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Understanding question and "
                    "retrieving evidence..."
                ):

                    query_start = time.perf_counter()

                    result = ask_conversational_question(
                        vector_store=video["vector_store"],
                        video_id=video_id,
                        question=question,
                        history=previous_history,
                        k=top_k
                    )

                    latency = (
                        time.perf_counter()
                        - query_start
                    )

                # Store answer and diagnostic details.

                assistant_message = {

                    "role": "assistant",

                    "content": result["answer"],

                    "sources": result["sources"],

                    "latency": latency,

                    "retrieved_count": (
                        result["retrieved_count"]
                    ),

                    "route": result["route"],

                    "original_question": (
                        result["original_question"]
                    ),

                    "rewritten_question": (
                        result["rewritten_question"]
                    ),

                    "fallback_used": (
                        result["fallback_used"]
                    ),

                    "final_top_k": (
                        result["final_top_k"]
                    )
                }

                st.markdown(
                    assistant_message["content"]
                )

                display_chat_details(
                    assistant_message
                )

                history.append(
                    assistant_message
                )

            except Exception as error:

                # Remove incomplete question from
                # memory if generation fails.

                history.pop()

                st.error(
                    f"Unable to generate answer: {error}"
                )


# =====================================
# EMPTY STATE
# =====================================

else:

    st.info(
        "Add a YouTube video or upload a file "
        "from the sidebar to get started."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("01. Transcribe")

        st.write(
            "Convert video and audio into "
            "timestamped transcripts."
        )

    with col2:

        st.subheader("02. Understand")

        st.write(
            "Generate summaries and extract "
            "important insights."
        )

    with col3:

        st.subheader("03. Retrieve & Verify")

        st.write(
            "Ask follow-up questions using "
            "conversational memory, semantic search "
            "and timestamp-based citations."
        )

    st.divider()

    st.subheader("How it works")

    st.code(
        "Video / Audio\n"
        "      â†“\n"
        "Audio Processing\n"
        "      â†“\n"
        "Timestamp-aware Transcription\n"
        "      â†“\n"
        "Overlapping Context Chunks\n"
        "      â†“\n"
        "MiniLM Embeddings\n"
        "      â†“\n"
        "ChromaDB + Video ID Filtering\n"
        "      â†“\n"
        "User Question + Conversation Memory\n"
        "      â†“\n"
        "History-aware Query Rewriting\n"
        "      â†“\n"
        "Adaptive Semantic Retrieval\n"
        "      â†“\n"
        "Groq LLM\n"
        "      â†“\n"
        "Answer + Validated Source IDs",
        language="text"
    )

