"""リポジトリ相対のパス定義。絶対パスはどこにも書かない。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE_SRC = ROOT / "third_party" / "GPT-SoVITS"
MODELS = ROOT / "models"
GSV_MODELS = MODELS / "gpt-sovits"
LOCAL_DATA = ROOT / "local_data"
CACHE = ROOT / ".cache"
