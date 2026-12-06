"""Wait for each parquet, extract pages, OCR them; repeat until all done."""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
RAW = os.path.join(ROOT, "data", "raw", "mmdocir", "parquet")
SHARDS = ["TAT-DQA_filter.parquet", "DUDE_filter.parquet", "MP-DocVQA_filter.parquet"]


def run(script: str) -> None:
    print(f"--- {script}", flush=True)
    subprocess.run([PY, os.path.join(ROOT, "scripts", script)], cwd=ROOT, check=False)


def main() -> int:
    while True:
        ready = [s for s in SHARDS if os.path.exists(os.path.join(RAW, s))]
        if not ready:
            time.sleep(30)
            continue
        run("extract_pages.py")
        run("ocr_pages.py")
        if len(ready) == len(SHARDS):
            print("all shards extracted and OCR attempted", flush=True)
            return 0
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
