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
    Optimized for Bengali (বাংলা লিপি), Banglish (English letters), and English.
    """

    # Contextual prompts to prime Whisper's vocabulary and phonetics
    PROMPTS = {
        "bangla": "বাংলা ভাষায় কথোপকথন। সঠিক যতিচিহ্ন ও শুদ্ধ বাংলা বানানে লিখুন। যেমন: 'আমি ভালো আছি, আপনি কেমন আছেন?'",
        "banglish": "Bangla and English mixed conversation (Banglish). যেমন: 'Ami bhalo achi', 'Meeting ache', 'Project deadline'.",
        "auto": "Conversation may contain Bengali and English. বাংলা ও ইংরেজি মিশ্রিত কথোপকথন।",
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
        language_mode: str = "banglish",
        custom_prompt: Optional[str] = None,
        response_format: str = "verbose_json"
    ) -> Dict[str, Any]:
        """
        Transcribes a single audio file (<25MB) using OpenAI Whisper API.

        language_mode options:
        - 'banglish': Transcribes spoken Bengali/English with Banglish optimization.
        - 'bangla': Transcribes in pure Bengali script (বাংলা হরফ).
        - 'auto': Whisper detects language automatically.
        - 'english': Forces English ('en') output.
        """
        audio_path = Path(audio_path).resolve()
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

        # Choose the right prompt for the selected mode
        prompt = custom_prompt if custom_prompt else self.PROMPTS.get(language_mode)

        # Set API language parameter:
        # Note: OpenAI Whisper API only supports specific ISO codes like 'en'.
        # For Bengali and Banglish, passing language=None allows Whisper's auto-detection
        # guided by our prompt to achieve the highest accuracy without 400 Bad Request errors.
        api_language = "en" if language_mode == "english" else None

        logger.info(f"Sending {audio_path.name} to Whisper API (Mode: {language_mode})...")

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
        language_mode: str = "banglish",
        custom_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Transcribes multiple chunks and merges them in chronological order.
        Handles long audio and video files of any duration.
        """
        combined_text_list = []
        all_segments = []
        total_duration = 0.0
        detected_language = "unknown"
        time_offset = 0.0

        total_chunks = len(chunk_paths)
        for i, raw_chunk_path in enumerate(chunk_paths, 1):
            chunk_path = Path(raw_chunk_path).resolve()
            logger.info(f"Processing chunk {i}/{total_chunks}: {chunk_path.name}")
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
