import hashlib
import json
import os
import re
import shutil
import sys
import time
import wave
from pathlib import Path

from google import genai

OUTPUT = Path("output")
OUTPUT.mkdir(exist_ok=True)

TEXT_MODEL = os.getenv("TEXT_MODEL", "gemini-3-flash-preview")
TTS_MODEL = os.getenv("TTS_MODEL", "gemini-3.8-flash-tts")
VOICE = os.getenv("TTS_VOICE", "Algenib")
MAX_TTS_CHARS = 1300
SECTION_COUNT = 5

API_KEYS = [os.getenv(f"GEMINI_API_KEY_{i}") for i in range(1, 6)]
API_KEYS = [key for key in API_KEYS if key and key.strip()]


class KeyPool:
    def __init__(self, keys):
        self.keys = keys
        self.cursor = 0

    def run(self, operation_name, operation):
        if not self.keys:
            raise RuntimeError("No Gemini API key found. Add GEMINI_API_KEY_1 in GitHub repository Secrets.")
        errors = []
        count = len(self.keys)
        start = self.cursor % count
        for offset in range(count):
            index = (start + offset) % count
            try:
                result = operation(genai.Client(api_key=self.keys[index], http_options={"api_version": "v1beta"}))
                self.cursor = (index + 1) % count
                print(f"{operation_name}: succeeded using configured key slot {index + 1}.")
                return result
            except Exception as exc:
                errors.append(f"key slot {index + 1}: {type(exc).__name__}: {exc}")
                print(f"{operation_name}: key slot {index + 1} failed; trying next configured key.")
        raise RuntimeError(f"{operation_name} failed with every configured key. " + " | ".join(errors))


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def save_state(path, state):
    atomic_text(path, json.dumps(state, indent=2, ensure_ascii=False))


def load_state(path, topic):
    if path.exists():
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if state.get("topic") == topic:
                return state
        except Exception:
            pass
    return {"topic": topic, "completed_sections": [], "completed_audio_chunks": [], "status": "started"}


def word_count(text):
    return len(re.findall(r"\b[\w'-]+\b", text))


def get_text(client, prompt):
    response = client.models.generate_content(model=TEXT_MODEL, contents=prompt)
    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise RuntimeError("The text model returned an empty response.")
    return text


def make_outline(pool, topic):
    prompt = f"""
Create a five-part story outline for an original YouTube "What If" video for a United States audience.

Video topic: {topic}

Make the story cinematic, plausible, suspenseful, emotionally engaging, and easy to narrate in natural American English. The five beats must form one continuous story:
1. Immediate hook and setup.
2. The situation becomes dangerous or unusual.
3. Escalation and an unexpected complication.
4. The biggest turning point and consequences.
5. Resolution with a memorable final thought.

Return only the five numbered outline beats. Do not write the full story.
"""
    return pool.run("Story outline", lambda client: get_text(client, prompt))


def make_section(pool, topic, outline, section_number, previous_text):
    previous_context = previous_text[-1800:] if previous_text else "This is the opening section."
    prompt = f"""
Write section {section_number} of 5 of one continuous original What If story.

TOPIC: {topic}

FULL STORY OUTLINE:
{outline}

PREVIOUS STORY CONTEXT (continue naturally; do not repeat it):
{previous_context}

Requirements:
- Write 130 to 160 words in natural American English.
- Narration only. No title, labels, bullet points, or stage directions.
- Cinematic documentary storytelling, vivid but believable details.
- Strong retention: each paragraph should move the story forward.
- Maintain continuity with the outline and previous section.
- Do not conclude the entire story unless this is section 5.
- Section 5 must deliver a satisfying ending.
Return only this section's narration.
"""
    return pool.run(f"Story section {section_number}", lambda client: get_text(client, prompt))


def split_for_tts(text, limit=MAX_TTS_CHARS):
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    sentences = []
    for paragraph in paragraphs:
        sentences.extend(piece.strip() for piece in re.split(r"(?<=[.!?])\s+", paragraph) if piece.strip())
    chunks, current = [], ""
    for sentence in sentences:
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            if cut < 1:
                cut = limit
            piece, sentence = sentence[:cut].strip(), sentence[cut:].strip()
            if current:
                chunks.append(current)
                current = ""
            if piece:
                chunks.append(piece)
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def synthesize_chunk(pool, text, destination):
    def request(client):
        response = client.models.generate_content(
            model=TTS_MODEL,
            contents=[{
                "role": "user",
                "parts": [{
                    "text": text,
                    "speech_metadata": {
                        "style": "Deep, mature male American narrator. Warm low pitch, confident cinematic documentary delivery, natural American accent, measured pace, and clear diction."
                    },
                }],
            }],
            config={
                "response_modalities": ["AUDIO"],
                "speech_config": {
                    "voice_config": {
                        "prebuilt_voice_config": {"voice_name": VOICE}
                    }
                },
            },
        )
        candidates = getattr(response, "candidates", None) or []
        if not candidates or not candidates[0].content:
            raise RuntimeError("TTS returned no candidate audio.")
        for part in candidates[0].content.parts or []:
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None) if inline else None
            if data:
                return data
        raise RuntimeError("TTS response did not contain audio bytes.")

    audio_bytes = pool.run("TTS chunk", request)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".wav.tmp")
    temp.write_bytes(audio_bytes)
    with wave.open(str(temp), "rb") as wav_file:
        if wav_file.getnframes() <= 0:
            raise RuntimeError("Generated audio chunk is empty.")
    temp.replace(destination)


def combine_wav_files(files, destination):
    if not files:
        raise RuntimeError("No audio chunks are available to combine.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".wav.tmp")
    with wave.open(str(files[0]), "rb") as first:
        params = first.getparams()
        if params.nframes <= 0:
            raise RuntimeError(f"Empty audio chunk: {files[0]}")
        with wave.open(str(temp), "wb") as output:
            output.setnchannels(params.nchannels)
            output.setsampwidth(params.sampwidth)
            output.setframerate(params.framerate)
            output.setcomptype(params.comptype, params.compname)
            for file_path in files:
                with wave.open(str(file_path), "rb") as source:
                    current = source.getparams()
                    if (current.nchannels != params.nchannels or current.sampwidth != params.sampwidth
                            or current.framerate != params.framerate or current.comptype != params.comptype):
                        raise RuntimeError(f"Audio format mismatch in chunk: {file_path}")
                    output.writeframes(source.readframes(source.getnframes()))
    temp.replace(destination)


def generate(topic):
    topic = topic.strip()
    if not topic:
        raise ValueError("Please provide a video topic.")
    pool = KeyPool(API_KEYS)
    topic_hash = hashlib.sha256(topic.encode("utf-8")).hexdigest()[:12]
    job_dir = OUTPUT / "jobs" / topic_hash
    sections_dir = job_dir / "sections"
    audio_dir = job_dir / "audio_chunks"
    state_path = job_dir / "progress.json"
    sections_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(state_path, topic)

    print(f"Topic: {topic}")
    print(f"Job workspace: {job_dir}")

    outline_path = job_dir / "outline.txt"
    if outline_path.exists() and outline_path.stat().st_size > 100:
        outline = outline_path.read_text(encoding="utf-8")
        print("Resume: existing outline found; skipping outline generation.")
    else:
        outline = make_outline(pool, topic)
        atomic_text(outline_path, outline)
        save_state(state_path, state)

    section_texts = []
    for number in range(1, SECTION_COUNT + 1):
        section_path = sections_dir / f"section_{number:02d}.txt"
        section = ""
        if section_path.exists():
            candidate = section_path.read_text(encoding="utf-8").strip()
            if word_count(candidate) >= 80:
                section = candidate
                print(f"Resume: section {number} already exists; skipping.")
        if not section:
            previous = "\n\n".join(section_texts)
            last_error = None
            for attempt in range(1, 4):
                try:
                    candidate = make_section(pool, topic, outline, number, previous).strip()
                    if word_count(candidate) < 80:
                        raise RuntimeError(f"Section too short ({word_count(candidate)} words).")
                    section = candidate
                    break
                except Exception as exc:
                    last_error = exc
                    print(f"Section {number}, attempt {attempt}/3 failed: {exc}")
                    if attempt < 3:
                        time.sleep(attempt * 2)
            if not section:
                raise RuntimeError(f"Could not complete story section {number}: {last_error}")
            atomic_text(section_path, section)
        section_texts.append(section)
        state["completed_sections"] = [
            i for i in range(1, number + 1) if (sections_dir / f"section_{i:02d}.txt").exists()
        ]
        state["status"] = f"story_section_{number}_complete"
        save_state(state_path, state)

    script = "\n\n".join(section_texts).strip()
    if word_count(script) < 500:
        raise RuntimeError(f"Completed story is too short ({word_count(script)} words); refusing to create an incomplete narration.")
    atomic_text(job_dir / "script.txt", script)
    chunks = split_for_tts(script)
    if not chunks:
        raise RuntimeError("The story could not be split into audio chunks.")
    print(f"Story complete: {word_count(script)} words; {len(chunks)} audio chunks.")

    for index, chunk_text in enumerate(chunks, start=1):
        chunk_path = audio_dir / f"chunk_{index:03d}.wav"
        if chunk_path.exists():
            try:
                with wave.open(str(chunk_path), "rb") as existing:
                    if existing.getnframes() > 0:
                        print(f"Resume: audio chunk {index}/{len(chunks)} already exists; skipping.")
                        continue
            except Exception:
                pass
        last_error = None
        for attempt in range(1, 4):
            try:
                synthesize_chunk(pool, chunk_text, chunk_path)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                print(f"Audio chunk {index}, attempt {attempt}/3 failed: {exc}")
                if attempt < 3:
                    time.sleep(attempt * 3)
        if last_error:
            raise RuntimeError(f"Audio chunk {index} could not be generated: {last_error}")
        state["completed_audio_chunks"] = sorted(
            int(p.stem.split("_")[1]) for p in audio_dir.glob("chunk_*.wav")
        )
        state["status"] = f"audio_chunk_{index}_complete"
        save_state(state_path, state)

    ordered_chunks = [audio_dir / f"chunk_{i:03d}.wav" for i in range(1, len(chunks) + 1)]
    missing = [str(path) for path in ordered_chunks if not path.exists()]
    if missing:
        raise RuntimeError("Missing audio chunks: " + ", ".join(missing))

    job_audio = job_dir / "narration.wav"
    combine_wav_files(ordered_chunks, job_audio)
    atomic_text(OUTPUT / "script.txt", script)
    shutil.copy2(job_audio, OUTPUT / "narration.wav")
    atomic_text(OUTPUT / "generation_report.txt", (
        f"Topic: {topic}\nWords: {word_count(script)}\nAudio chunks: {len(chunks)}\n"
        f"Text model: {TEXT_MODEL}\nTTS model: {TTS_MODEL}\nVoice: {VOICE}\nJob folder: {job_dir}\n"
    ))
    state["status"] = "completed"
    state["completed_audio_chunks"] = list(range(1, len(chunks) + 1))
    save_state(state_path, state)
    print("SUCCESS: Complete script and narration.wav are ready.")


if __name__ == "__main__":
    topic = os.getenv("VIDEO_TOPIC", "").strip()
    if not topic and len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:]).strip()
    if not topic:
        print('Set VIDEO_TOPIC or run: python main.py "Your topic"')
        sys.exit(2)
    generate(topic)
