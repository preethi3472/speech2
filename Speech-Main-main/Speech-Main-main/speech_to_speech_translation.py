import argparse
import queue
import numpy as np
import sounddevice as sd
import soundfile as sf
import asyncio
import tempfile

# ASR
from faster_whisper import WhisperModel

# Translation
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

# TTS
import edge_tts

VOICE_BY_LANG = {
    "hi": "hi-IN-SwaraNeural",
    "ta": "ta-IN-PallaviNeural",
    "te": "te-IN-ShrutiNeural",
    "ml": "ml-IN-SobhanaNeural",
    "kn": "kn-IN-SapnaNeural",
    "en": "en-US-AriaNeural",
    "es": "es-ES-ElviraNeural",
    "fr": "fr-FR-DeniseNeural",
    "de": "de-DE-KatjaNeural",
    "it": "it-IT-ElsaNeural",
    "pt": "pt-BR-FranciscaNeural",
    "ru": "ru-RU-DariyaNeural",
    "ja": "ja-JP-NanamiNeural",
    "ko": "ko-KR-SunHiNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
}

def pick_voice_for_lang(lang: str) -> str:
    """Return the TTS voice for a given language."""
    return VOICE_BY_LANG.get(lang, VOICE_BY_LANG["en"])


LANG_CODE_TO_M2M = {
    "en": "en", "hi": "hi", "ta": "ta", "te": "te", "ml": "ml", "kn": "kn",
    "es": "es", "fr": "fr", "de": "de", "it": "it", "pt": "pt", "ru": "ru",
    "ja": "ja", "ko": "ko", "zh": "zh",
}



# ---------------- Core Functions ----------------

def transcribe_with_whisper(wav_path: str, device: str = "auto"):
    model = WhisperModel("small", device=("cuda" if device == "cuda" else "auto"), compute_type="auto")
    segments, info = model.transcribe(
        wav_path,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
    )
    text_parts = [seg.text for seg in segments]
    transcript = " ".join(t.strip() for t in text_parts).strip()
    detected = info.language or "en"
    return transcript, detected


def translate_text_m2m(text: str, src_lang: str, tgt_lang: str) -> str:
    tokenizer = M2M100Tokenizer.from_pretrained("facebook/m2m100_418M")
    model = M2M100ForConditionalGeneration.from_pretrained("facebook/m2m100_418M")

    src_tag = LANG_CODE_TO_M2M.get(src_lang, src_lang)
    tgt_tag = LANG_CODE_TO_M2M.get(tgt_lang, tgt_lang)

    tokenizer.src_lang = src_tag
    encoded = tokenizer(text, return_tensors="pt")
    generated_tokens = model.generate(
        **encoded,
        forced_bos_token_id=tokenizer.get_lang_id(tgt_tag),
        max_length=512,
    )
    out = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
    return out


async def speak_with_edge_tts(text: str, lang: str):
    """Generate TTS and play directly (no saving)."""
    voice = VOICE_BY_LANG.get(lang, VOICE_BY_LANG["en"])
    communicator = edge_tts.Communicate(text, voice=voice)

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmpfile:
        await communicator.save(tmpfile.name)
        data, samplerate = sf.read(tmpfile.name)
        sd.play(data, samplerate)
        sd.wait()


# ---------------- Live Mode ----------------

def live_translate(target_lang="fr", block_duration=3, samplerate=16000):
    q = queue.Queue()

    def callback(indata, frames, time, status):
        if status:
            print(status)
        q.put(indata.copy())

    print(f"🎤 Live translation started (→ {target_lang}). Speak now, Ctrl+C to stop.")

    with sd.InputStream(samplerate=samplerate, channels=1, dtype="float32", callback=callback):
        try:
            while True:
                # Collect audio chunk
                chunk = []
                for _ in range(int(samplerate * block_duration / 1024)):
                    data = q.get()
                    chunk.append(data)
                audio_block = np.concatenate(chunk, axis=0)

                tmp_path = "live_chunk.wav"
                sf.write(tmp_path, audio_block, samplerate)

                # ASR
                transcript, detected = transcribe_with_whisper(tmp_path)

                if transcript.strip():
                    # Translate
                    translated = translate_text_m2m(transcript, detected, target_lang)
                    print(f"{detected} → {target_lang}: {translated}")

                    # Speak immediately
                    asyncio.run(speak_with_edge_tts(translated, target_lang))
        except KeyboardInterrupt:
            print("\n🛑 Live translation stopped.")


# ---------------- CLI ----------------

def main():
    parser = argparse.ArgumentParser(description="Speech-to-Speech Live Translation")
    parser.add_argument("--live", action="store_true", help="Enable live translation mode")
    parser.add_argument("--target_lang", type=str, default="fr", help="Target language code")
    args = parser.parse_args()

    if args.live:
        live_translate(args.target_lang)
    else:
        print("Use --live for real-time translation")

if __name__ == "__main__":
    main()
