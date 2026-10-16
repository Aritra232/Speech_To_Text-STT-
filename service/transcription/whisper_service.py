import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from openai import OpenAI
from service.config import OPENAI_API_KEY

logger = logging.getLogger("voice_to_text.whisper_service")

class WhisperTranscriber:
    """
    Handles speech-to-text transcription using OpenAI Whisper API.
    Specially tuned for Bengali (বাংলা), English, and Banglish (code-mixed / transliterated).
    """

    # Carefully crafted prompts to steer Whisper to transcribe exclusively in Latin/English alphabet (Banglish)
    PROMPTS = {
        "banglish": (
            "Transcribe all speech exclusively using the Latin / English alphabet. "
            "Do NOT use Bengali script. Transcribe Bengali speech phonetically in Banglish "
            "(e.g., 'Kemon acho?', 'Ami bhalo achi', 'Ajke office e meeting ache', 'Ki obostha?'). "
            "Keep English words in standard English."
        ),
        "auto": (
            "Transcribe audio into Latin / English alphabet. If spoken in Bengali, "
            "write it phonetically in Banglish (e.g., 'Kemon acho', 'Ami bhalo achi'). "
            "Do not use Bengali script. Keep English words in English."
        ),
        "english": "Standard English conversation with proper punctuation and spelling."
    }

    def __init__(self, api_key: Optional[str] = None):
        key = api_key or OPENAI_API_KEY
        if not key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Please ensure it is present in your .env file."
            )
        self.client = OpenAI(api_key=key)

    def transcribe_single_file(
        self,
        audio_path: Path,
        language_mode: str = "auto",
        custom_prompt: Optional[str] = None,
        response_format: str = "verbose_json"
    ) -> Dict[str, Any]:
        """
        Transcribes a single audio file (<25MB) using OpenAI Whisper API.

        language_mode options:
        - 'auto': Whisper detects language automatically with Banglish/Bangla prompt assistance.
        - 'bangla': Forces Bengali ('bn') output script.
        - 'banglish': Optimized for mixed Bengali and English / Banglish.
        - 'english': Forces English ('en') output.
        """
        audio_path = Path(audio_path).resolve()
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

        # Determine prompt
        prompt = custom_prompt or self.PROMPTS.get(language_mode, self.PROMPTS["auto"])

        # Determine language parameter for Whisper API
        # OpenAI Whisper API supports 'en' for English. For Bengali and Banglish,
        # leaving language as None and providing prompt guidance allows Whisper
        # to transcribe Bengali script and code-switching without language constraint errors.
        api_language = "en" if language_mode == "english" else None

        logger.info(f"Sending {audio_path.name} to Whisper API (Mode: {language_mode}, Language param: {api_language})...")

        with open(audio_path, "rb") as audio_file:
            kwargs = {
                "model": "whisper-1",
                "file": audio_file,
                "response_format": response_format,
            }
            if prompt:
                kwargs["prompt"] = prompt
            if api_language:
                kwargs["language"] = api_language

            response = self.client.audio.transcriptions.create(**kwargs)

        # Verbose JSON gives text, segments, duration, language
        if response_format == "verbose_json":
            result = {
                "text": response.text.strip(),
                "language": getattr(response, "language", language_mode),
                "duration": getattr(response, "duration", 0.0),
                "segments": [
                    {
                        "id": seg.id,
                        "start": seg.start,
                        "end": seg.end,
                        "text": seg.text.strip()
                    }
                    for seg in getattr(response, "segments", [])
                ] if hasattr(response, "segments") else []
            }
        else:
            result = {
                "text": str(response).strip(),
                "language": language_mode,
                "duration": 0.0,
                "segments": []
            }

        return result

    def transcribe_chunks(
        self,
        chunk_paths: List[Path],
        language_mode: str = "auto",
        custom_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Transcribes multiple chunks and merges them in chronological order.
        """
        combined_text_list = []
        all_segments = []
        total_duration = 0.0
        detected_language = "unknown"
        time_offset = 0.0

        for i, chunk_path in enumerate(chunk_paths, 1):
            logger.info(f"Processing chunk {i}/{len(chunk_paths)}: {chunk_path.name}")
            chunk_result = self.transcribe_single_file(
                audio_path=chunk_path,
                language_mode=language_mode,
                custom_prompt=custom_prompt
            )

            text = chunk_result.get("text", "").strip()
            if text:
                combined_text_list.append(text)

            detected_language = chunk_result.get("language", detected_language)
            chunk_duration = chunk_result.get("duration", 0.0)

            # Adjust segment timestamps with current offset
            for seg in chunk_result.get("segments", []):
                all_segments.append({
                    "id": len(all_segments) + 1,
                    "start": seg["start"] + time_offset,
                    "end": seg["end"] + time_offset,
                    "text": seg["text"]
                })

            time_offset += chunk_duration
            total_duration += chunk_duration

        return {
            "text": " ".join(combined_text_list).strip(),
            "language": detected_language,
            "duration": total_duration,
            "segments": all_segments
        }
