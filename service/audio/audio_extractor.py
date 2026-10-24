import os
import subprocess
import re
import uuid
import logging
from pathlib import Path
from typing import List, Optional
import imageio_ffmpeg
from service.config import TEMP_DIR, MAX_FILE_SIZE_BYTES, ALL_SUPPORTED_EXTENSIONS

logger = logging.getLogger("voice_to_text.audio_extractor")

class AudioExtractor:
    """
    Handles extraction, conversion, compression, and splitting of audio from video or audio files.
    Robust against long videos/audios, special characters in filenames, and size limits.
    """

    def __init__(self, temp_dir: Optional[Path] = None):
        self.temp_dir = temp_dir or TEMP_DIR
        try:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        try:
            self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            if os.path.exists(self.ffmpeg_exe) and hasattr(os, "chmod"):
                try:
                    os.chmod(self.ffmpeg_exe, 0o755)
                except Exception:
                    pass
        except Exception:
            self.ffmpeg_exe = "ffmpeg"

    def is_supported(self, file_path: Path) -> bool:
        """Check if file format is supported."""
        return file_path.suffix.lower() in ALL_SUPPORTED_EXTENSIONS

    def extract_audio(
        self,
        input_file: Path,
        output_format: str = "mp3",
        sample_rate: int = 16000,
        bitrate: str = "64k",
        mono: bool = True
    ) -> Path:
        """
        Extracts audio from video or media file and converts to clean 16kHz mono MP3.
        16kHz mono 64k MP3 compresses 1 hour of speech into ~28MB, making it extremely fast.
        """
        input_path = Path(input_file).resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        # Generate a safe, sanitized filename to prevent issues with spaces/brackets in FFmpeg
        clean_stem = re.sub(r'[^a-zA-Z0-9_-]', '_', input_path.stem)[:40]
        safe_id = f"{clean_stem}_{uuid.uuid4().hex[:8]}"
        output_filename = f"{safe_id}_extracted.{output_format}"
        output_path = self.temp_dir / output_filename

        # Build FFmpeg command
        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-i", str(input_path),
            "-vn",
        ]

        if mono:
            cmd.extend(["-ac", "1"])
        if sample_rate:
            cmd.extend(["-ar", str(sample_rate)])
        if bitrate and output_format == "mp3":
            cmd.extend(["-acodec", "libmp3lame", "-b:a", bitrate])

        cmd.append(str(output_path))

        # Check if file is already an audio file supported directly by Whisper
        is_audio = input_path.suffix.lower() in ALL_SUPPORTED_EXTENSIONS and input_path.suffix.lower() not in {".mp4", ".mkv", ".mov", ".avi", ".flv", ".wmv"}
        file_size = input_path.stat().st_size

        try:
            logger.info(f"Extracting and compressing audio from {input_path.name}...")
            # Use DEVNULL for stdout to prevent pipe buffer hangs on long videos
            result = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True
            )

            if result.returncode != 0:
                logger.warning(f"FFmpeg error: {result.stderr}")
                if is_audio and file_size <= MAX_FILE_SIZE_BYTES:
                    logger.info("Using original audio file directly as fallback.")
                    return input_path
                raise RuntimeError(f"Audio extraction failed: {result.stderr.splitlines()[-1] if result.stderr else 'Unknown error'}")

            if not output_path.exists() or output_path.stat().st_size == 0:
                if is_audio and file_size <= MAX_FILE_SIZE_BYTES:
                    return input_path
                raise RuntimeError("Audio extraction produced an empty or missing file.")

            logger.info(f"Audio extracted successfully: {output_path.name} ({output_path.stat().st_size / (1024*1024):.2f} MB)")
            return output_path
        except Exception as e:
            if is_audio and file_size <= MAX_FILE_SIZE_BYTES:
                logger.warning(f"FFmpeg execution failed ({e}), using direct audio file.")
                return input_path
            raise

    def get_duration(self, file_path: Path) -> float:
        """Returns duration in seconds using FFmpeg."""
        cmd = [
            self.ffmpeg_exe,
            "-i", str(file_path)
        ]
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        for line in result.stderr.splitlines():
            if "Duration:" in line:
                try:
                    time_part = line.split("Duration:")[1].split(",")[0].strip()
                    h, m, s = time_part.split(":")
                    return float(h) * 3600 + float(m) * 60 + float(s)
                except Exception:
                    pass
        return 0.0

    def split_audio_if_needed(
        self,
        audio_path: Path,
        max_size_bytes: int = MAX_FILE_SIZE_BYTES,
        chunk_duration_seconds: int = 600  # 10 minutes per chunk (~4.8MB each in 64k mono MP3)
    ) -> List[Path]:
        """
        Splits large audio files into smaller valid MP3 chunks if they exceed 24MB.
        Ensures each chunk has valid MP3 headers so Whisper can transcribe them accurately.
        """
        audio_path = Path(audio_path).resolve()
        file_size = audio_path.stat().st_size

        if file_size <= max_size_bytes:
            return [audio_path]

        logger.info(f"File size {file_size / (1024*1024):.2f}MB exceeds limit ({max_size_bytes / (1024*1024):.2f}MB). Splitting into chunks...")

        clean_stem = re.sub(r'[^a-zA-Z0-9_-]', '_', audio_path.stem)[:30]
        split_id = f"chunk_{clean_stem}_{uuid.uuid4().hex[:8]}"
        chunk_pattern = self.temp_dir / f"{split_id}_%04d.mp3"

        # Split with re-encode to guarantee clean MP3 headers for every chunk
        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-i", str(audio_path),
            "-f", "segment",
            "-segment_time", str(chunk_duration_seconds),
            "-acodec", "libmp3lame",
            "-ac", "1",
            "-ar", "16000",
            "-b:a", "64k",
            str(chunk_pattern)
        ]

        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            logger.warning(f"Re-encode split failed: {result.stderr}. Trying copy mode...")
            cmd_copy = [
                self.ffmpeg_exe,
                "-y",
                "-i", str(audio_path),
                "-f", "segment",
                "-segment_time", str(chunk_duration_seconds),
                "-c", "copy",
                str(chunk_pattern)
            ]
            result = subprocess.run(cmd_copy, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"Failed to split audio: {result.stderr}")

        chunks = sorted(self.temp_dir.glob(f"{split_id}_*.mp3"))
        if not chunks:
            raise RuntimeError("Splitting audio produced no chunk files.")

        logger.info(f"Successfully split audio into {len(chunks)} chunks.")
        return chunks

    def cleanup(self, files: List[Path]) -> None:
        """Removes temporary files safely."""
        for f in files:
            try:
                if f and f.exists() and f.is_file():
                    f.unlink()
            except Exception as e:
                logger.warning(f"Could not remove temp file {f}: {e}")
