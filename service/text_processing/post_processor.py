import json
import logging
import re
from pathlib import Path
from typing import Dict, Any, List, Optional
from openai import OpenAI
from service.config import OPENAI_API_KEY, OUTPUT_DIR

logger = logging.getLogger("voice_to_text.text_processor")

class TextProcessor:
    """
    Handles text cleanup, punctuation, Banglish/Bangla formatting using GPT-4o-mini,
    chunk-safe processing for long audio/video transcripts, and exporting to TXT, SRT, JSON.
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
        """Removes consecutive repeating sentences or words caused by Whisper hallucination loops."""
        if not text:
            return text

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

    def _split_into_text_chunks(self, text: str, max_words: int = 500) -> List[str]:
        """
        Splits long transcripts into manageable paragraph/sentence chunks so that
        GPT-4o-mini never hits token limits or truncates output on long videos/audios.
        """
        words = text.split()
        if len(words) <= max_words:
            return [text]

        chunks = []
        current_chunk_words = []
        for word in words:
            current_chunk_words.append(word)
            # Break chunk at sentence-ending punctuation or when max_words is reached
            if len(current_chunk_words) >= max_words and re.search(r'[.!?।]$', word):
                chunks.append(' '.join(current_chunk_words))
                current_chunk_words = []

        if current_chunk_words:
            chunks.append(' '.join(current_chunk_words))

        return chunks

    def convert_to_banglish(self, text: str, model: str = "gpt-4o-mini") -> str:
        """
        Converts any Bengali speech/script into natural phonetic Banglish (English/Latin letters),
        while keeping English words in standard English.
        Chunk-safe: Works for any duration, even multi-hour videos.
        """
        if not self.client or not text.strip():
            return text

        cleaned_input = self.clean_repetitions(text)
        text_chunks = self._split_into_text_chunks(cleaned_input, max_words=500)
        results = []

        system_prompt = (
            "You are an expert bilingual speech-to-text transliterator for Bengali, English, and Banglish speech.\n"
            "Convert the provided speech transcript directly into clean Latin/Banglish (Bangla in English alphabet) and English.\n"
            "CRITICAL RULES:\n"
            "1. Transliterate Bengali words phonetically into natural, standard Banglish (e.g., 'Kemon acho?', 'Ami bhalo achi', 'Ki obostha?', 'Ajke meeting ache', 'Kaj korteso').\n"
            "2. Keep ALL English words in standard English (e.g., dataset, model, train, presentation, meeting, project, January, February, deadline, sir, topic, okay, confirm).\n"
            "3. NEVER output Bengali script (বাংলা হরফ).\n"
            "4. Add natural sentence punctuation (. , ?) and proper capitalization.\n"
            "5. Never decline, refuse, or say you cannot transcribe. Return ONLY the final transcript text."
        )

        for chunk in text_chunks:
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Text to transliterate:\n{chunk}"}
                    ],
                    temperature=0.1
                )
                converted = response.choices[0].message.content.strip()
                if "I'm sorry" in converted or "does not contain coherent speech" in converted:
                    results.append(chunk)
                else:
                    results.append(converted)
            except Exception as e:
                logger.warning(f"Error during chunk Banglish transliteration: {e}")
                results.append(chunk)

        final_result = ' '.join(results)
        return self.clean_repetitions(final_result)

    def polish_bangla(self, text: str, model: str = "gpt-4o-mini") -> str:
        """
        Polishes pure Bengali script transcript with proper Bengali punctuation (দাঁড়ি, কমা),
        fixing minor phonetic typos while preserving spoken English words.
        Chunk-safe for long files.
        """
        if not self.client or not text.strip():
            return text

        cleaned_input = self.clean_repetitions(text)
        text_chunks = self._split_into_text_chunks(cleaned_input, max_words=500)
        results = []

        system_prompt = (
            "You are an expert Bengali editor.\n"
            "Clean and format the Bengali speech transcript.\n"
            "RULES:\n"
            "1. Output in beautiful, grammatically correct Bengali script (বাংলা লিপি).\n"
            "2. Add accurate punctuation (দাঁড়ি ।, কমা ,, প্রশ্নবোধক চিহ্ন ?).\n"
            "3. If English technical or loan words exist (like 'meeting', 'project', 'computer', 'deadline'), keep them in English or natural Bengali phonetic script.\n"
            "4. Return ONLY the polished Bengali text."
        )

        for chunk in text_chunks:
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Bengali text to polish:\n{chunk}"}
                    ],
                    temperature=0.1
                )
                polished = response.choices[0].message.content.strip()
                results.append(polished)
            except Exception as e:
                logger.warning(f"Error during chunk Bengali polish: {e}")
                results.append(chunk)

        final_result = ' '.join(results)
        return self.clean_repetitions(final_result)

    def polish_text(
        self,
        raw_text: str,
        style: str = "banglish_clean",
        model: str = "gpt-4o-mini"
    ) -> str:
        """
        Enhances transcript text using GPT based on requested style.
        """
        if not self.client or not raw_text.strip():
            return raw_text

        if style == "banglish_clean":
            return self.convert_to_banglish(raw_text, model=model)
        elif style == "bangla_clean":
            return self.polish_bangla(raw_text, model=model)

        # Generic enhance_punctuation
        text_chunks = self._split_into_text_chunks(raw_text, max_words=500)
        results = []

        system_prompt = (
            "You are an expert bilingual speech editor. Add proper punctuation, capitalization, "
            "and spacing to the transcript. Preserve all original words and scripts exactly as spoken. "
            "Return ONLY the formatted text."
        )

        for chunk in text_chunks:
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Text to punctuate:\n{chunk}"}
                    ],
                    temperature=0.1
                )
                results.append(response.choices[0].message.content.strip())
            except Exception as e:
                logger.warning(f"Error during punctuation: {e}")
                results.append(chunk)

        return ' '.join(results)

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
        """Exports segments to SubRip (.srt) subtitle format."""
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
