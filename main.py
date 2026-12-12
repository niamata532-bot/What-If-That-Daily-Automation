import os
import sys
import base64
from pathlib import Path
from google import genai

OUTPUT = Path("output")
OUTPUT.mkdir(exist_ok=True)

# Three Google AI Studio API keys
API_KEYS = [
    os.getenv("GEMINI_API_KEY_1"),
    os.getenv("GEMINI_API_KEY_2"),
    os.getenv("GEMINI_API_KEY_3"),
]
API_KEYS = [key for key in API_KEYS if key]

TEXT_MODEL = "gemini-3-flash-preview"
TTS_MODEL = "gemini-3.8-flash-tts"

def generate(topic):
    if not API_KEYS:
        raise RuntimeError("Add Google API keys in GitHub Secrets.")

    last_error = None

    for key in API_KEYS:
        try:
            client = genai.Client(
                api_key=key,
                http_options={"api_version": "v1beta"}
            )

            prompt = f"""
Write an original 5-minute YouTube What If story
for an American audience.

Topic: {topic}

Requirements:
- Powerful opening hook.
- Suspenseful storytelling.
- Natural American English.
- Deep, cinematic storytelling style.
- Engaging ending.
- Narration only.
"""

            result = client.models.generate_content(
                model=TEXT_MODEL,
                contents=prompt
            )

            script = result.text.strip()
            (OUTPUT / "script.txt").write_text(
                script, encoding="utf-8"
            )

            audio = client.interactions.create(
                model=TTS_MODEL,
                input=[{
                    "type": "user_input",
                    "content": [{
                        "type": "text",
                        "text": script,
                        "annotations": [{
                            "type": "speech_metadata",
                            "style": (
                                "Deep, mature male American narrator. "
                                "Low-pitched, warm cinematic voice, "
                                "confident documentary storytelling, "
                                "natural American accent, measured pace."
                            )
                        }]
                    }]
                }],
                response_format={"type": "audio"},
                generation_config={
                    "speech_config": [
                        {"voice": "Algenib"}
                    ]
                }
            )

            audio_data = audio.output_audio.data

            with open(OUTPUT / "narration.wav", "wb") as f:
                f.write(base64.b64decode(audio_data))

            print("SUCCESS: Script and narration created!")
            return

        except Exception as error:
            last_error = error
            print("Key failed. Trying next key...")

    raise RuntimeError(f"All keys failed: {last_error}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python main.py "Your topic"')
        sys.exit(1)

    generate(" ".join(sys.argv[1:]))
