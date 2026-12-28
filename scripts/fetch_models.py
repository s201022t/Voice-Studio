"""モデルと上流コードを固定リビジョンで取得し、SHA-256を照合する。ネット接続が必要なのはこの処理だけ。"""
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "scripts/models.json").read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, target: Path, expected: str | None) -> None:
    if target.is_file() and (expected is None or digest(target) == expected):
        print("OK  ", target.relative_to(ROOT))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    print("取得", target.relative_to(ROOT), flush=True)
    with urllib.request.urlopen(url, timeout=60) as source, part.open("wb") as out:
        while block := source.read(1 << 20):
            out.write(block)
    if expected and digest(part) != expected:
        part.unlink()
        raise SystemExit(f"ハッシュが一致しません: {target.name}（破損または改変の可能性）")
    part.replace(target)


def main() -> None:
    for engine in SPEC["engines"]:
        folder = ROOT / "third_party" / engine["dir"]
        if not folder.is_dir():
            folder.parent.mkdir(exist_ok=True)
            subprocess.check_call(["git", "clone", "--filter=blob:none", "--no-checkout", engine["repo"], str(folder)])
            subprocess.check_call(["git", "-C", str(folder), "checkout", "--detach", engine["commit"]])
        head = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
        if head != engine["commit"]:
            raise SystemExit(f"{engine['dir']}のコミットが固定値と異なります。third_party/{engine['dir']}を確認してください。")
    for model in SPEC["models"]:
        source = model.get("url") or f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/"
        folder = ROOT / "models" / model["dir"]
        for name, expected in model["files"].items():
            fetch(source + name, folder / name, expected)
        for name, (original, expected) in model.get("halved", {}).items():
            target, whole = folder / name, folder / f"original_{name}"
            if target.is_file() and digest(target) == expected:
                print("OK  ", target.relative_to(ROOT))
                continue
            fetch(source + name, whole, original)
            print("変換", target.relative_to(ROOT), flush=True)
            sys.path.insert(0, str(ROOT / "backend"))
            from voice_studio.irodori import halve

            halve(whole, target)
            if digest(target) != expected:
                raise SystemExit(f"変換した重みが想定と違います: {name}")
            whole.unlink()  # 4.7GB。変換後は使わない
    import nltk

    for package in SPEC["nltk"]:
        if not nltk.download(package, download_dir=str(ROOT / "models/nltk_data"), quiet=True):
            raise SystemExit(f"NLTKデータを取得できません: {package}")
    print("完了")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
