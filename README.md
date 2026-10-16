# 🎙️ Voice to Text AI System (Banglish & English Transcriber)

An end-to-end speech-to-text extraction system built with Python, OpenAI Whisper, and FFmpeg. Supports **MP3, MP4, WAV, M4A, MKV, WEBM**, and transcribes speech **exclusively in the English / Latin alphabet (Banglish & English, e.g. "Kemon acho", "Ami bhalo achi")** without requiring any Bengali fonts or script!

---

## 📁 Project Architecture

The codebase is organized into clean, modular services inside the `service/` directory, with `app.py` as the main orchestrator:

```text
voice_to_text/
│
├── service/                          # Modular services directory
│   ├── __init__.py
│   ├── config.py                     # API configuration & file limits
│   ├── pipeline.py                   # Unified end-to-end pipeline
│   ├── audio/                        # Audio processing module
│   │   ├── __init__.py
│   │   └── audio_extractor.py        # Extracts audio from video/audio, auto-splits if > 24MB
│   ├── transcription/                # OpenAI Whisper integration
│   │   ├── __init__.py
│   │   └── whisper_service.py        # Bangla, Banglish & English prompt-tuned Whisper API
│   └── text_processing/              # Text formatting and post-processing
│       ├── __init__.py
│       └── post_processor.py         # Punctuation formatting, Bangla script conversion & exports
│
├── services/                         # Alias package (supports both 'import service' & 'import services')
├── web/                              # Premium responsive Web Interface
│   └── index.html
├── output/                           # Auto-saved transcripts (.txt, .srt, .json)
├── temp/                             # Temporary audio extraction cache
├── app.py                            # Main application (Web UI & CLI runner)
├── requirements.txt                  # Python dependencies
└── .env                              # OpenAI API Key configuration
```

---

## ⚡ Quick Start

### 1. Run the Web Interface (Drag & Drop UI)
Simply run `app.py` without arguments:
```powershell
python app.py
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.
- **Drag & drop** any MP3, MP4, WAV, M4A, MKV file.
- Select your preferred language mode:
  - 🌐 **Auto Detect** (স্বয়ংক্রিয়)
  - 🔤 **Banglish** (বাংলা + English code-mixed conversation)
  - 🇧🇩 **বাংলা** (Bengali Script output)
  - 🇬🇧 **English**
- Click **Extract Voice to Text**.
- Copy or download as **.TXT**, **.SRT** (Subtitles for YouTube/Premiere), or **.JSON**.

---

### 2. Run in Terminal (CLI Mode)
You can directly transcribe any file from the command line:

```powershell
# Basic extraction (Auto-detect):
python app.py -f "path/to/video.mp4"

# Banglish extraction with punctuation polish:
python app.py -f "sample_banglish.mp4" -m banglish -p enhance_punctuation

# Bangla script output:
python app.py -f "sample_banglish.mp4" -m bangla -p bangla_script

# English extraction:
python app.py -f "lecture.mp3" -m english
```

#### CLI Options:
| Flag | Description | Options |
|---|---|---|
| `-f`, `--file` | Path to audio or video file | Any `.mp3`, `.mp4`, `.wav`, `.m4a`, `.mkv`, etc. |
| `-m`, `--mode` | Spoken language mode | `auto` (default), `banglish`, `bangla`, `english` |
| `-p`, `--polish` | AI text post-processing | `enhance_punctuation`, `bangla_script`, `banglish_clean` |
| `--port` | Port for Web UI | e.g. `--port 8080` (Default: `8000`) |

---

## 💡 Key Highlights

1. **Any Media Input**: Drop an MP4 video or MP3 audio — FFmpeg automatically strips video and compresses audio to optimal 16kHz mono audio.
2. **Handles Files > 24MB**: If a file is a 1-hour podcast or video exceeding 24MB, the pipeline automatically chunks the audio, transcribes each segment, and reconstructs the full transcript without user intervention.
3. **True Banglish & Bangla Support**: Uses specialized Whisper system prompts and optional GPT post-processing to handle mixed Bengali-English phrasing without awkward misspellings.
4. **Export Formats**: Every transcription automatically generates:
   - `_transcript.txt`: Clean, readable text.
   - `_subtitles.srt`: Timestamped subtitle track ready for video players or editors.
   - `_data.json`: Full metadata, detected language, and segment timestamps.
