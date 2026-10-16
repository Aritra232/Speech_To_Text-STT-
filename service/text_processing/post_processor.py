import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from openai import OpenAI
from service.config import OPENAI_API_KEY, OUTPUT_DIR

logger = logging.getLogger("voice_to_text.text_processor")

class TextProcessor:
    """
    Handles text cleanup, punctuation, Banglish/Bangla formatting using GPT-4o-mini,
    and exporting to TXT, SRT (subtitles), and JSON.
    """

    def __init__(self, api_key: Optional[str] = None):
        key = api_key or OPENAI_API_KEY
        self.client = OpenAI(api_key=key) if key else None

    @staticmethod
    def has_bengali_script(text: str) -> bool:
        """Checks if text contains Bengali Unicode characters (U+0980 to U+09FF)."""
        return any('\u0980' <= ch <= '\u09FF' for ch in text)

    def convert_to_banglish(self, text: str, model: str = "gpt-4o-mini") -> str:
        """
        Converts any Bengali script into natural phonetic Banglish (English/Latin letters),
        e.g., 'কেমন আছো' -> 'Kemon acho', 'আমি ভালো আছি' -> 'Ami bhalo achi'.
        Keeps English words in standard English.
        """
        if not self.client or not text.strip():
            return text

        system_prompt = (
            "You are an expert transcriber. The user wants the output EXCLUSIVELY in the English/Latin alphabet. "
            "Never output Bengali script/letters (no বাংলা হরফ). "
            "Convert any Bengali speech or Bengali script phonetically into natural, standard Banglish "
            "(for example: 'কেমন আছো?' -> 'Kemon acho?', 'আমি ভালো আছি' -> 'Ami bhalo achi', 'আজকে মিটিং আছে' -> 'Ajke meeting ache'). "
            "Keep existing English words in English. Add natural punctuation."
        )

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Convert this text to pure Latin/Banglish English letters:\n\n{text}"}
                ],
                temperature=0.2
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"Could not convert to Banglish: {e}")
            return text

    def polish_text(
        self,
        raw_text: str,
        style: str = "banglish_clean",
        model: str = "gpt-4o-mini"
    ) -> str:
        """
        Enhances transcript text using GPT.
        style options:
        - 'banglish_clean': Formats natural Banglish text with clear Latin spelling and punctuation.
        - 'enhance_punctuation': Adds accurate punctuation and spacing while keeping Latin letters.
        """
        if not self.client or not raw_text.strip():
            return raw_text

        # If Bengali characters exist, convert them to Banglish first
        if self.has_bengali_script(raw_text):
            return self.convert_to_banglish(raw_text, model=model)

        prompts = {
            "banglish_clean": (
                "Format this transcript into clean, readable Banglish and English using ONLY the Latin/English alphabet. "
                "Ensure natural spelling (e.g. 'Kemon acho', 'Ami bhalo achi'), proper punctuation, and capitalize sentences. "
                "Never use Bengali script."
            ),
            "enhance_punctuation": (
                "You are an expert bilingual editor. Add proper punctuation, capitalization, and sentence spacing. "
                "Keep words in Latin/English characters (Banglish/English). Never output Bengali script."
            )
        }

        system_prompt = prompts.get(style, prompts["banglish_clean"])

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Format this transcript in Latin/Banglish:\n\n{raw_text}"}
                ],
                temperature=0.2
            )
            polished = response.choices[0].message.content.strip()
            return polished
        except Exception as e:
            logger.warning(f"Could not polish text with GPT: {e}. Returning raw text.")
            return raw_text

    @staticmethod
    def format_timestamp_srt(seconds: float) -> str:
        """Converts float seconds into SRT format HH:MM:SS,mmm"""
        millis = int(round((seconds - int(seconds)) * 1000))
        total_seconds = int(seconds)
        s = total_seconds % 60
        m = (total_seconds // 60) % 60
        h = total_seconds // 3600
        return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"

    def export_srt(self, segments: List[Dict[str, Any]], output_path: Path) -> Path:
        """
        Exports segments to SubRip (.srt) subtitle format.
        """
        output_path = Path(output_path).resolve()
        lines = []
        for i, seg in enumerate(segments, 1):
            start_str = self.format_timestamp_srt(seg.get("start", 0.0))
            end_str = self.format_timestamp_srt(seg.get("end", 0.0))
            text = seg.get("text", "").strip()
            lines.append(f"{i}\n{start_str} --> {end_str}\n{text}\n")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return output_path

    def export_txt(self, text: str, output_path: Path) -> Path:
        """Exports text to plain .txt file."""
        output_path = Path(output_path).resolve()
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        return output_path

    def export_json(self, data: Dict[str, Any], output_path: Path) -> Path:
        """Exports full metadata and transcript to .json file."""
        output_path = Path(output_path).resolve()
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return output_path
