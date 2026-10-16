# Alias to allow both 'import service' and 'import services'
import sys
from pathlib import Path

# Add project root to sys.path if not present
ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from service import *
from service.pipeline import VoiceToTextPipeline

__all__ = ["VoiceToTextPipeline"]
