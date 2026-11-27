#!/usr/bin/env python3
"""Download Ternary-Bonsai-27B-dspark-Q4_1.gguf with progress tracking."""
import sys
import time
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/prism-ml/Ternary-Bonsai-27B-gguf/resolve/main/Ternary-Bonsai-27B-dspark-Q4_1.gguf"
DST = Path(r"D:\LLM Models\Ternary-Bonsai-27B-dspark-Q4_1.gguf")


def download():
    if DST.exists():
        print(f"Target file already exists: {DST} ({DST.stat().st_size / 1e9:.2f} GB)")
        return 0

    tmp_dst = DST.with_suffix(".download")
    if tmp_dst.exists():
        tmp_dst.unlink()

    print(f"Downloading DSpark drafter from Hugging Face...")
    print(f"URL: {URL}")
    print(f"Destination: {DST}")

    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    t_start = time.time()
    last_report = t_start
    downloaded = 0

    with urllib.request.urlopen(req) as resp, open(tmp_dst, "wb") as f_out:
        total_size = int(resp.headers.get("Content-Length", 0))
        print(f"File size: {total_size / 1e9:.2f} GB")

        chunk_size = 4 * 1024 * 1024  # 4 MB chunks
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f_out.write(chunk)
            downloaded += len(chunk)

            now = time.time()
            if now - last_report > 3 or downloaded == total_size:
                pct = (downloaded / total_size * 100) if total_size else 0
                elapsed = now - t_start
                speed_mb = (downloaded / 1e6) / max(elapsed, 0.001)
                rem_sec = (total_size - downloaded) / max(speed_mb * 1e6, 1) if total_size else 0
                print(f"Progress: {downloaded / 1e9:.2f}/{total_size / 1e9:.2f} GB ({pct:.1f}%) | "
                      f"Speed: {speed_mb:.1f} MB/s | ETA: {rem_sec:.0f}s")
                last_report = now

    tmp_dst.rename(DST)
    print(f"\nDownload completed successfully in {time.time() - t_start:.1f}s!")
    print(f"Saved to: {DST}")
    return 0


if __name__ == "__main__":
    sys.exit(download())
