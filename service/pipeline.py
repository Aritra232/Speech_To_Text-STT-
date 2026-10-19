import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from service.config import OUTPUT_DIR, TEMP_DIR
from service.audio.audio_extractor import AudioExtractor
from service.transcription.whisper_service import WhisperTranscriber
from service.text_processing.post_processor import TextProcessor

logger = logging.getLogger("voice_to_text.pipeline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

class VoiceToTextPipeline:
    """
    End-to-end pipeline:
    1. Input media (MP3, MP4, MKV, WAV, M4A, etc.)
    2. Extract audio & compress to optimal 16kHz mono MP3
    3. Split into chunks if > 24MB (handles long videos/audios)
    4. Transcribe using Whisper (Bangla / English / Banglish support)
    5. Optional post-processing (formatting, punctuation, script conversion)
    6. Export to TXT, SRT, JSON
    7. Clean temp files
    """

    def __init__(self, api_key: Optional[str] = None):
        self.audio_extractor = AudioExtractor(temp_dir=TEMP_DIR)
        self.transcriber = WhisperTranscriber(api_key=api_key)
        self.text_processor = TextProcessor(api_key=api_key)

    def process(
        self,
        input_file: str | Path,
        language_mode: str = "auto",
        polish_style: Optional[str] = None,
        save_outputs: bool = True,
        cleanup_temp: bool = True
    ) -> Dict[str, Any]:
        """
        Executes full speech-to-text extraction.

        Parameters:
        - input_file: Path to MP3, MP4, WAV, M4A, etc.
        - language_mode: 'auto', 'bangla', 'banglish', 'english'
        - polish_style: None, 'enhance_punctuation', 'bangla_script', 'banglish_clean'
        - save_outputs: Whether to auto-save .txt, .srt, and .json to output/
        - cleanup_temp: Whether to remove extracted temp audio chunks
        """
        input_path = Path(input_file).resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"File not found: {input_path}")

        logger.info(f"Starting pipeline for: {input_path.name}")
        temp_files_to_clean = []

        try:
            # 1. Extract audio & convert to clean 32kHz mono MP3 (prevents stereo phase cancellation)
            extracted_audio = self.audio_extractor.extract_audio(input_path)
            temp_files_to_clean.append(extracted_audio)

            # 2. Check if chunking is needed (if > 24MB)
            chunks = self.audio_extractor.split_audio_if_needed(extracted_audio)
            if len(chunks) > 1:
                temp_files_to_clean.extend(chunks)

            # 3. Transcribe audio chunks
            transcription_result = self.transcriber.transcribe_chunks(
                chunk_paths=chunks,
                language_mode=language_mode
            )

            raw_text = transcription_result.get("text", "")
            duration = transcription_result.get("duration", 0.0)
            segments = transcription_result.get("segments", [])

            # 4. Clean repetitions & enforce Latin/Banglish output (no Bengali script)
            raw_text = self.text_processor.clean_repetitions(raw_text)
            final_text = raw_text

            if language_mode in ["banglish", "auto"] or self.text_processor.has_bengali_script(final_text):
                logger.info("Converting transcript to natural Latin Banglish (English letters)...")
                final_text = self.text_processor.convert_to_banglish(final_text)
            elif polish_style and final_text:
                logger.info(f"Polishing text with style: {polish_style}...")
                final_text = self.text_processor.polish_text(final_text, style=polish_style)

            final_text = self.text_processor.clean_repetitions(final_text)

            # 5. Statistics
            word_count = len(final_text.split()) if final_text else 0

            result = {
                "filename": input_path.name,
                "language_detected": transcription_result.get("language", language_mode),
                "language_mode": language_mode,
                "duration_seconds": round(duration, 2),
                "word_count": word_count,
                "text": final_text,
                "raw_text": raw_text,
                "segments": segments,
                "files_saved": {}
            }

            # 6. Auto-save output files
            if save_outputs:
                stem = input_path.stem
                txt_path = OUTPUT_DIR / f"{stem}_transcript.txt"
                srt_path = OUTPUT_DIR / f"{stem}_subtitles.srt"
                json_path = OUTPUT_DIR / f"{stem}_data.json"

                self.text_processor.export_txt(final_text, txt_path)
                if segments:
                    self.text_processor.export_srt(segments, srt_path)
                self.text_processor.export_json(result, json_path)

                result["files_saved"] = {
                    "txt": str(txt_path),
                    "srt": str(srt_path) if segments else None,
                    "json": str(json_path)
                }
                logger.info(f"Outputs successfully saved in: {OUTPUT_DIR}")

            return result

        finally:
            if cleanup_temp:
                self.audio_extractor.cleanup(temp_files_to_clean)
