import gradio as gr
import asyncio

from speech_to_speech_translation import (
    transcribe_with_whisper,
    translate_text_m2m,
    speak_with_edge_tts,
    VOICE_BY_LANG,
)

# Process input audio -> translate -> speak
def translate_and_speak(audio_file, target_langs):
    transcript, detected_lang = transcribe_with_whisper(audio_file)

    output_text = f"📝 Transcript ({detected_lang}): {transcript}\n\n"

    # For each target language, translate and play audio
    for lang in target_langs:
        translated = translate_text_m2m(transcript, detected_lang, lang)
        output_text += f"🌍 {detected_lang} → {lang}: {translated}\n"

        # Speak immediately (async)
        asyncio.run(speak_with_edge_tts(translated, lang))

    return output_text


# Gradio UI
demo = gr.Interface(
    fn=translate_and_speak,
    inputs=[
        gr.Audio(sources=["microphone", "upload"], type="filepath", label="🎤 Input Speech"),
        gr.CheckboxGroup(
            choices=["hi", "ta", "te", "ml", "kn", "es", "fr", "de", "ja", "ko", "zh"],
            label="🌍 Select Target Languages",
        ),
    ],
    outputs=gr.Textbox(label="📖 Transcript & Translations"),
    title="🎤 Live Speech Translation",
    description="Speak or upload audio → Transcribe → Translate → Speak translation directly."
)

if __name__ == "__main__":
    demo.launch()
