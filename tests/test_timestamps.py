
from dotenv import load_dotenv

load_dotenv()

from pathlib import Path
from core.transcriber import transcribe_with_timestamps
import json

chunks = sorted(
    Path("downloades").glob("*_chunk_0.wav"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not chunks:
    raise FileNotFoundError("No audio chunks found.")

audio_path = str(chunks[0])

print("Testing audio:", audio_path)

result = transcribe_with_timestamps(
    [audio_path],
    language="english"
)

print("\nTotal duration:", result["duration"], "seconds")
print("Total segments:", len(result["segments"]))

print("\nFirst 5 timestamped segments:")

for segment in result["segments"][:5]:
    print(json.dumps(segment, indent=4))

with open("timestamp_output.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=4, ensure_ascii=False)

print("\nResults saved to timestamp_output.json")
