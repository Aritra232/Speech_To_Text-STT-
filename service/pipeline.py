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
    End-to-end robust speech-to-text pipeline:
    1. Input media: MP3, MP4, MKV, WAV, M4A, etc. (Any duration, short or multi-hour)
    2. Extract audio & compress to efficient 16kHz mono MP3
    3. Auto-split into valid chunks if > 24MB (handles 1-hour, 2-hour, 3-hour files)
    4. Transcribe using OpenAI Whisper API with dedicated Bangla / Banglish / English prompts
    5. Mode-aware post-processing (Bangla script, Latin Banglish, or Auto)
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
        language_mode: str = "banglish",
        polish_style: Optional[str] = None,
        save_outputs: bool = True,
        cleanup_temp: bool = True
    ) -> Dict[str, Any]:
        """
        Executes full speech-to-text extraction.

        Parameters:
        - input_file: Path to audio or video file
        - language_mode:
            'banglish': Transcribes spoken Bengali in English/Latin letters (e.g. 'Kemon acho')
            'bangla': Transcribes in authentic Bengali script (e.g. 'কেমন আছো')
            'auto': Auto-detects and preserves spoken script
            'english': Pure English transcription
        - polish_style: Optional post-processing style ('banglish_clean', 'bangla_clean', 'enhance_punctuation')
        """
        input_path = Path(input_file).resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"File not found: {input_path}")

        logger.info(f"Starting pipeline for: {input_path.name} (Mode: {language_mode})")
        temp_files_to_clean = []

        try:
            # 1. Extract audio & compress to 16kHz mono MP3
            extracted_audio = self.audio_extractor.extract_audio(input_path)
            if extracted_audio != input_path:
                temp_files_to_clean.append(extracted_audio)

            # 2. Check if chunking is needed (if > 24MB for long videos/audios)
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

            # 4. Clean repeating loops
            cleaned_text = self.text_processor.clean_repetitions(raw_text)

            # 5. Mode-specific post-processing
            if language_mode == "banglish":
                # User wants Latin Banglish (English alphabet, e.g. "Kemon acho")
                logger.info("Applying Banglish transliteration (English letters)...")
                final_text = self.text_processor.convert_to_banglish(cleaned_text)
            elif language_mode == "bangla":
                # User wants authentic Bengali script (বাংলা হরফ)
                logger.info("Preserving and polishing pure Bengali script...")
                if polish_style != "none":
                    final_text = self.text_processor.polish_bangla(cleaned_text)
                else:
                    final_text = cleaned_text
            elif language_mode == "english":
                final_text = cleaned_text
            else:
                # auto mode: keep original detected words and punctuate if requested
                if polish_style:
                    final_text = self.text_processor.polish_text(cleaned_text, style=polish_style)
                else:
                    final_text = cleaned_text

            final_text = self.text_processor.clean_repetitions(final_text)

            # 6. Statistics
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

            # 7. Auto-save output files
            if save_outputs:
                stem = re_stem = Path(input_path.stem).name
                txt_path = OUTPUT_DIR / f"{re_stem}_transcript.txt"
                srt_path = OUTPUT_DIR / f"{re_stem}_subtitles.srt"
                json_path = OUTPUT_DIR / f"{re_stem}_data.json"

                try:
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
                except Exception as save_err:
                    logger.warning(f"Could not write output files: {save_err}")

            return result

        finally:
            if cleanup_temp:
                self.audio_extractor.cleanup(temp_files_to_clean)
