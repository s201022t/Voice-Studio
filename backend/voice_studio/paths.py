"""リポジトリ相対のパス定義。絶対パスはどこにも書かない。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = ROOT / "third_party"
ENGINE_SRC = THIRD_PARTY / "GPT-SoVITS"
MODELS = ROOT / "models"
GSV_MODELS = MODELS / "gpt-sovits"
# テストでは本人のデータと混ざらないように保存先を差し替える。
LOCAL_DATA = Path(os.environ.get("VOICE_STUDIO_DATA") or ROOT / "local_data").resolve()
CACHE = ROOT / ".cache"
