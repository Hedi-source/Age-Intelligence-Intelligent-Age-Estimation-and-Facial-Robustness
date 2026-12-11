"""Download pinned upstream sources and publicly linked pilot weights only."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/mivolo_pilot"
SOURCE_REVISION = "37475e3f8818b5f22448003feec3e64b01bfb188"
V2_REVISION = "e8bdd8aec21ae468cbfe73b41f52550105ad8fbf"
EXPECTED_V2_SHA256 = "96efb47051c038ebeec74b73b4253c5fd000433e5afcab7deee0bd8f3fa7bf18"
CANDIDATES = {
    "v1_imdb_age": "17ysOqgG3FUyEuxrV3Uh49EpmuOiGDxrq",
    "v1_imdb_age_gender": "1NlsNEVijX2tjMe8LBb1rI56WB_ADVHeP",
    "v1_utk_age": "1LtDfAJrWrw-QA9U5IuC3_JImbvAQhrJE",
    "v1_utk_age_gender": "1hKFmIR6fjHMevm-a9uPEAkDLrTAh-W4D",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(url, path, minimum=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    try:
        subprocess.run(["curl.exe", "--fail", "--location", "--silent", "--show-error",
                        "--connect-timeout", "20", "--max-time", "300", "--output", str(temp), url], check=True)
        with temp.open("rb") as stream:
            head = stream.read(65536).lstrip().lower()
        if head.startswith((b"<!doctype", b"<html")):
            if b"quota exceeded" in head or b"too many users" in head:
                raise ValueError("Google Drive download quota exceeded; do not bypass.")
            raise ValueError("HTML response instead of an artifact; not treated as a checkpoint.")
        if temp.stat().st_size < minimum:
            raise ValueError("Download smaller than expected; not treated as a checkpoint.")
        temp.replace(path)
        return {"url": url, "sha256": digest(path), "bytes": path.stat().st_size}
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="Also attempt the five publicly linked checkpoints.")
    args = parser.parse_args()
    manifest_path = BASE / "downloads.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"artifacts": {}}
    def get(key, url, path, minimum=1):
        previous = manifest["artifacts"].get(key)
        if previous and Path(path).is_file() and digest(path) == previous.get("sha256"):
            return
        try:
            manifest["artifacts"][key] = {"status": "downloaded", **download(url, path, minimum)}
        except Exception as exc:
            manifest["artifacts"][key] = {"status": "unavailable", "url": url, "error": str(exc)}
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(key, manifest["artifacts"][key]["status"], flush=True)
    for name in ["mivolo/model/create_timm_model.py", "mivolo/model/mivolo_model.py",
                 "mivolo/model/cross_bottleneck_attn.py", "mivolo/data/misc.py", "LICENSE", "README.md"]:
        get("source/"+name, f"https://raw.githubusercontent.com/WildChlamydia/MiVOLO/{SOURCE_REVISION}/{name}", BASE / "upstream" / name)
    for package in ["mivolo", "mivolo/model", "mivolo/data"]:
        # Namespace files only: no upstream package installer/detector imports.
        (BASE / "upstream" / package / "__init__.py").write_text("", encoding="utf-8")
    for name in ["config.json", "configuration_mivolo.py", "modeling_mivolo.py", "mivolo_image_processor.py", "README.md"]:
        get("v2/"+name, f"https://huggingface.co/iitolstykh/mivolo_v2/resolve/{V2_REVISION}/{name}", BASE / "weights/v2" / name)
    if args.weights:
        get("v2/weights", f"https://huggingface.co/iitolstykh/mivolo_v2/resolve/{V2_REVISION}/model.safetensors", BASE / "weights/v2/model.safetensors", 10_000_000)
        record = manifest["artifacts"]["v2/weights"]
        if record["status"] == "downloaded" and record["sha256"] != EXPECTED_V2_SHA256:
            raise ValueError("V2 checkpoint differs from the pinned publisher LFS SHA-256.")
        for key, file_id in CANDIDATES.items():
            get(key, f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t", BASE / "weights" / (key+".pth.tar"), 10_000_000)


if __name__ == "__main__":
    main()
