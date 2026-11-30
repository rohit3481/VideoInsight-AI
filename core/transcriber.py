
import os
import whisper
from pydub import AudioSegment


# =====================================
# MODEL CONFIGURATION
# =====================================

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

_model = None


# =====================================
# LOAD WHISPER MODEL
# =====================================

def load_model():

    global _model

    if _model is None:

        print(f"Loading Whisper model: {WHISPER_MODEL}")

        _model = whisper.load_model(
            WHISPER_MODEL,
            device="cpu"
        )

        print("Whisper model loaded.")

    return _model


# =====================================
# LANGUAGE CONFIGURATION
# =====================================

def get_transcription_options(language="english"):

    language = language.lower().strip()

    if language in ["hindi", "hinglish"]:

        return {
            "task": "translate",
            "language": "hi",
            "fp16": False
        }

    return {
        "task": "transcribe",
        "language": "en",
        "fp16": False
    }


# =====================================
# BASIC WHISPER TRANSCRIPTION
# =====================================

def transcribe_chunk_whisper(
    chunk_path,
    language="english"
):

    model = load_model()

    options = get_transcription_options(language)

    result = model.transcribe(
        chunk_path,
        **options
    )

    return result["text"].strip()


def transcribe_chunk(
    chunk_path,
    language="english"
):

    return transcribe_chunk_whisper(
        chunk_path,
        language
    )


def transcribe_all(
    chunks,
    language="english"
):

    full_transcript = []

    print("Using local Whisper model.")

    for i, chunk_path in enumerate(chunks):

        print(
            f"Transcribing chunk "
            f"{i + 1}/{len(chunks)}"
        )

        text = transcribe_chunk(
            chunk_path,
            language
        )

        full_transcript.append(text)

    print("Transcription complete.")

    return " ".join(full_transcript).strip()


# =====================================
# TIMESTAMP-AWARE TRANSCRIPTION
# =====================================

def transcribe_whisper_segments(
    chunk_path,
    offset=0.0,
    language="english"
):

    model = load_model()

    options = get_transcription_options(language)

    result = model.transcribe(
        chunk_path,
        **options
    )

    segments = []

    for segment in result["segments"]:

        text = segment["text"].strip()

        if text:

            segments.append({

                "start": round(
                    offset + segment["start"], 2
                ),

                "end": round(
                    offset + segment["end"], 2
                ),

                "text": text,

                "timestamp_type": "whisper_segment"

            })

    return segments


# =====================================
# COMPLETE TIMESTAMPED TRANSCRIPT
# =====================================

def transcribe_with_timestamps(
    chunks,
    language="english"
):

    all_segments = []

    offset = 0.0

    print("\nUsing local Whisper model.")

    print(f"Selected language: {language}")

    if language.lower() in ["hindi", "hinglish"]:

        print(
            "Translating Hindi/Hinglish "
            "audio into English."
        )

    for i, chunk_path in enumerate(chunks):

        print(
            f"Transcribing chunk "
            f"{i + 1}/{len(chunks)}"
        )

        segments = transcribe_whisper_segments(
            chunk_path=chunk_path,
            offset=offset,
            language=language
        )

        all_segments.extend(segments)

        duration = len(
            AudioSegment.from_wav(chunk_path)
        ) / 1000

        offset += duration

    transcript = " ".join(
        segment["text"]
        for segment in all_segments
    )

    print("\nTranscription complete.")

    print(
        f"Total segments: {len(all_segments)}"
    )

    print(
        f"Audio duration: {offset:.2f} seconds"
    )

    return {

        "text": transcript,

        "segments": all_segments,

        "duration": round(offset, 2)

    }
