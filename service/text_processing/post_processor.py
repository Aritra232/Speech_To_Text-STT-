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

    @staticmethod
    def clean_repetitions(text: str) -> str:
        """
        Removes consecutive repeating sentences, clauses, or words caused by Whisper hallucination loops.
        """
        if not text:
            return text
        import re

        # Remove known leaked prompt phrases if any
        leaked = [
            r"Keep English words in standard English\.?",
            r"Do NOT use Bengali script\.?",
            r"Transcribe all speech exclusively using the Latin / English alphabet\.?"
        ]
        for l in leaked:
            text = re.sub(l, "", text, flags=re.IGNORECASE)

        # Remove consecutive duplicate sentences (e.g. "Sentence. Sentence.")
        sentences = re.split(r'(?<=[.!?\n])\s+', text)
        cleaned_sentences = []
        for s in sentences:
            s_clean = s.strip()
            if not s_clean:
                continue
            if cleaned_sentences and cleaned_sentences[-1].lower() == s_clean.lower():
                continue
            cleaned_sentences.append(s_clean)
        text = ' '.join(cleaned_sentences)

        # Remove consecutive duplicate words repeated 3+ times
        text = re.sub(r'\b(\w+)(?:\s+\1){2,}\b', r'\1', text, flags=re.IGNORECASE)
        return text.strip()

    def convert_to_banglish(self, text: str, model: str = "gpt-4o-mini") -> str:
        """
        Converts any Bengali speech into natural phonetic Banglish (English/Latin letters),
        while keeping English words in standard English.
        """
        if not self.client or not text.strip():
            return text

        # First clean any repeating loops
        cleaned_input = self.clean_repetitions(text)

        system_prompt = (
            "You are a direct, phonetic speech-to-text transliterator for Bengali, English, and Banglish speech. "
            "Convert the provided speech transcript directly into clean Latin/Banglish (Bangla in English alphabet) and English. "
            "RULES:\n"
            "- Keep ALL English words in standard English (e.g., dataset, model, train, presentation, meeting, January, February, apply, sir, topic, okay, ready, confirm, decision, project).\n"
            "- Transliterate Bengali words phonetically into natural Banglish (e.g., Tomar eta, kaj korteso, poroborti meeting e, ogular shob gulane lekho, jeta jar bhalo hoy, bujhe jabe).\n"
            "- NEVER output Bengali script.\n"
            "- Never apologize, decline, refuse, or say you cannot transcribe. Always output the transliterated text directly.\n"
            "- Add natural sentence punctuation (. , ?) and capitalization.\n"
            "- Return ONLY the final transcript text."
        )

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Text to transliterate:\n{cleaned_input}"}
                ],
                temperature=0.1
            )
            converted = response.choices[0].message.content.strip()
            # If the model erroneously produced a refusal, fallback to cleaned input
            if "I'm sorry" in converted or "does not contain coherent speech" in converted:
                return cleaned_input
            return self.clean_repetitions(converted)
        except Exception as e:
            logger.warning(f"Could not convert to Banglish: {e}")
            return cleaned_input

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
