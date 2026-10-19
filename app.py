import os
import sys
import argparse
from pathlib import Path

# Fix Windows console UTF-8 output for Bengali script and emojis
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import aiofiles

from web.index_template import HTML_CONTENT
from service.pipeline import VoiceToTextPipeline
from service.config import TEMP_DIR, OUTPUT_DIR, ALL_SUPPORTED_EXTENSIONS

# Initialize FastAPI application
fastapi_app = FastAPI(
    title="Voice to Text AI",
    description="Speech-to-text extractor supporting MP3, MP4, and diverse media with Bangla, English & Banglish support.",
    version="1.0.0"
)

# Standard ASGI entry point for Vercel, Gunicorn, Uvicorn
app = fastapi_app

fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Middleware to normalize Vercel serverless rewrite paths
@fastapi_app.middleware("http")
async def vercel_url_normalize_middleware(request: Request, call_next):
    path = request.scope.get("path", "")
    method = request.method

    if method == "POST":
        # If Vercel rewrote POST request to /api/index.py, map to /api/transcribe
        if path in ["/api/index.py", "/api/index", "/api/index/", "/", "/api", "/api/"]:
            request.scope["path"] = "/api/transcribe"
    else:
        for prefix in ["/api/index.py", "/api/index"]:
            if path == prefix or path.startswith(prefix + "/"):
                remainder = path[len(prefix):]
                request.scope["path"] = remainder if remainder else "/"
                break

    response = await call_next(request)
    return response



# Custom 404 handler: serve the main web UI for browser visits
@fastapi_app.exception_handler(404)
async def custom_404_handler(request: Request, exc):
    if "text/html" in request.headers.get("accept", "") or not request.url.path.startswith("/api/"):
        return HTMLResponse(content=HTML_CONTENT)
    return JSONResponse(status_code=404, content={"detail": "Not Found"})

# Initialize pipeline instance
pipeline = VoiceToTextPipeline()

@fastapi_app.get("/static/lame.min.js")
@fastapi_app.get("/lame.min.js")
async def serve_lame_js():
    lame_path = Path(__file__).parent / "web" / "lame.min.js"
    if lame_path.exists():
        return FileResponse(lame_path, media_type="application/javascript")
    return JSONResponse(status_code=404, content={"detail": "Not Found"})

@fastapi_app.get("/", response_class=HTMLResponse)
@fastapi_app.get("/api", response_class=HTMLResponse)
@fastapi_app.get("/api/", response_class=HTMLResponse)
@fastapi_app.get("/api/index", response_class=HTMLResponse)
@fastapi_app.get("/api/index.py", response_class=HTMLResponse)
async def serve_index():
    """Serves the modern web interface."""
    return HTMLResponse(content=HTML_CONTENT)

@fastapi_app.post("/", response_class=JSONResponse)
@fastapi_app.post("/api", response_class=JSONResponse)
@fastapi_app.post("/api/", response_class=JSONResponse)
@fastapi_app.post("/api/index", response_class=JSONResponse)
@fastapi_app.post("/api/index.py", response_class=JSONResponse)
@fastapi_app.post("/api/transcribe", response_class=JSONResponse)
@fastapi_app.post("/api/transcribe/", response_class=JSONResponse)
@fastapi_app.post("/transcribe", response_class=JSONResponse)
@fastapi_app.post("/transcribe/", response_class=JSONResponse)
async def transcribe_media_api(
    file: UploadFile = File(...),
    language_mode: str = Form("auto"),
    polish_style: str = Form("")
):
    """
    API endpoint for file upload and voice-to-text extraction.
    Supports MP3, MP4, WAV, M4A, MKV, etc.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALL_SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{file_ext}'. Supported: {', '.join(sorted(ALL_SUPPORTED_EXTENSIONS))}"
        )

    # Save uploaded file to temp dir
    temp_upload_path = TEMP_DIR / f"upload_{file.filename}"
    try:
        async with aiofiles.open(temp_upload_path, "wb") as out_file:
            while content := await file.read(1024 * 1024):  # 1MB chunks
                await out_file.write(content)

        # Execute extraction pipeline
        result = pipeline.process(
            input_file=temp_upload_path,
            language_mode=language_mode,
            polish_style=polish_style if polish_style else None,
            save_outputs=True
        )

        return JSONResponse(content=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Clean up initial uploaded raw file
        if temp_upload_path.exists():
            try:
                temp_upload_path.unlink()
            except Exception:
                pass

@fastapi_app.get("/api/download/{filename}")
@fastapi_app.get("/download/{filename}")
async def download_output_file(filename: str):
    """Download a generated transcript or subtitle file."""
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Requested file not found.")
    return FileResponse(path=file_path, filename=filename)


def run_cli_mode(args):
    """Executes transcription directly from the terminal."""
    input_file = Path(args.file).resolve()
    if not input_file.exists():
        print(f"Error: File not found: {input_file}")
        sys.exit(1)

    print("=" * 60)
    print(f"🎙️  Processing File: {input_file.name}")
    print(f"🌐  Language Mode: {args.mode}")
    print(f"✨  Post-Processing: {args.polish or 'None'}")
    print("=" * 60)

    try:
        res = pipeline.process(
            input_file=input_file,
            language_mode=args.mode,
            polish_style=args.polish if args.polish != "none" else None,
            save_outputs=True
        )

        print("\n" + "=" * 60)
        print("📝 EXTRACTED TRANSCRIPT:")
        print("=" * 60)
        print(res["text"])
        print("=" * 60)
        print(f"📊 Duration: {res['duration_seconds']}s | Word Count: {res['word_count']} words")
        print("💾 Saved Files:")
        for fmt, path in res.get("files_saved", {}).items():
            if path:
                print(f"   - [{fmt.upper()}]: {path}")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error during processing: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Voice to Text AI: Extract speech from MP3, MP4, and more (Bangla, English, Banglish)."
    )
    parser.add_argument(
        "-f", "--file",
        type=str,
        help="Path to media file (MP3, MP4, WAV, M4A, etc.) to transcribe in CLI mode."
    )
    parser.add_argument(
        "-m", "--mode",
        type=str,
        default="banglish",
        choices=["banglish", "auto", "english"],
        help="Language mode: banglish, auto, english (Default: banglish - English letters e.g. 'Kemon acho')."
    )
    parser.add_argument(
        "-p", "--polish",
        type=str,
        default="banglish_clean",
        choices=["banglish_clean", "enhance_punctuation", "none"],
        help="Formatting style (Default: banglish_clean)."
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address for web server (Default: 127.0.0.1)."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for web server (Default: 8000)."
    )

    args = parser.parse_args()

    if args.file:
        run_cli_mode(args)
    else:
        print("=" * 65)
        print("🚀 Starting Voice to Text Web Interface...")
        print(f"🔗 Local Web App: http://{args.host}:{args.port}")
        print("📁 Supports: MP3, MP4, WAV, M4A, MKV, WEBM and more")
        print("🌐 Languages: Bangla (বাংলা), Banglish & English")
        print("ℹ️  Tip: You can also use CLI mode anytime via:")
        print(f"   python app.py -f your_file.mp4 --mode banglish")
        print("=" * 65)
        uvicorn.run("app:fastapi_app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
