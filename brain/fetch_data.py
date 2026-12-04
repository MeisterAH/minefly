"""Idempotent downloader for the FlyWire connectome data files this project needs.

Run: python3 fetch_data.py
Re-running skips files that already exist with the expected size.
"""
import sys
import requests

import config


def fetch_file(url: str, dest_path, expected_size: int | None, chunk_size: int = 1 << 20) -> None:
    if dest_path.exists():
        actual = dest_path.stat().st_size
        if expected_size is None or actual == expected_size:
            print(f"[skip] {dest_path.name} already present ({actual:,} bytes)")
            return
        print(f"[redo] {dest_path.name} exists but size {actual:,} != expected {expected_size:,}, re-downloading")

    print(f"[get]  {dest_path.name} <- {url}")
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0)) or expected_size
        downloaded = 0
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r       {downloaded:,} / {total:,} bytes ({pct:5.1f}%)", end="", flush=True)
                else:
                    print(f"\r       {downloaded:,} bytes", end="", flush=True)
        print()

    final_size = tmp_path.stat().st_size
    if expected_size is not None and final_size != expected_size:
        tmp_path.unlink()
        raise RuntimeError(
            f"{dest_path.name}: downloaded size {final_size:,} != expected {expected_size:,}, aborting"
        )
    tmp_path.rename(dest_path)
    print(f"[done] {dest_path.name} ({final_size:,} bytes)")


def main() -> int:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for key, spec in config.DATA_FILES.items():
        dest = config.RAW_DIR / spec["filename"]
        try:
            fetch_file(spec["url"], dest, spec["size"])
        except Exception as e:
            print(f"[FAIL] {key}: {e}", file=sys.stderr)
            return 1
    print("All files present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
