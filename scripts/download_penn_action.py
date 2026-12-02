"""Download the original Penn Action archive with resumable progress."""

import argparse
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz"
EXPECTED_BYTES = 3235203923  # Official server Content-Length, checked 2026-11-09.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/Penn_Action"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "Penn_Action.tar.gz"
    part = args.output_dir / "Penn_Action.tar.gz.part"
    offset = part.stat().st_size if part.exists() else 0
    if target.exists() and target.stat().st_size == EXPECTED_BYTES:
        print("Archive already downloaded; hashing.", flush=True)
    else:
        if not part.exists():
            part.touch()
        remaining = EXPECTED_BYTES - offset
        chunk_size = 8 * 1024 * 1024
        count = (remaining + chunk_size - 1) // chunk_size
        spans = [(offset + chunk_size * i,
                  min(offset + chunk_size * (i + 1), EXPECTED_BYTES) - 1) for i in range(count)]

        def fetch(chunk_number, start, end):
            chunk = args.output_dir / f"Penn_Action.chunk{chunk_number:02d}.part"
            expected = end - start + 1
            for attempt in range(5):
                current = chunk.stat().st_size if chunk.exists() else 0
                if current > expected:
                    raise RuntimeError(f"Oversized chunk {chunk}")
                if current == expected:
                    return chunk
                try:
                    request = urllib.request.Request(URL, headers={"Range": f"bytes={start+current}-{end}"})
                    with urllib.request.urlopen(request, timeout=120) as response:
                        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start+current}-{end}/"):
                            raise RuntimeError(f"Invalid range response for chunk {chunk_number}: {response.status}")
                        with chunk.open("ab") as output:
                            while block := response.read(1024 * 1024):
                                output.write(block)
                except (OSError, RuntimeError) as exc:
                    print(f"Retrying range {chunk_number+1}, attempt {attempt+1}: {exc}", flush=True)
            raise RuntimeError(f"Incomplete chunk {chunk_number}: {chunk.stat().st_size}/{expected}")

        print(f"Downloading {remaining:,} remaining bytes in {count} short ranges", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = {pool.submit(fetch, i, start, end): i for i, (start, end) in enumerate(spans)}
            for job in as_completed(jobs):
                chunk = job.result()
                if (jobs[job] + 1) % 20 == 0 or jobs[job] == count - 1:
                    print(f"Completed range {jobs[job]+1}/{count}", flush=True)
        with target.open("wb") as output:
            with part.open("rb") as source:
                while block := source.read(4 * 1024 * 1024):
                    output.write(block)
            for i in range(count):
                chunk = args.output_dir / f"Penn_Action.chunk{i:02d}.part"
                with chunk.open("rb") as source:
                    while block := source.read(4 * 1024 * 1024):
                        output.write(block)
        if target.stat().st_size != EXPECTED_BYTES:
            raise RuntimeError(f"Incomplete archive: {target.stat().st_size:,} bytes")
        part.unlink()
        for i in range(count):
            (args.output_dir / f"Penn_Action.chunk{i:02d}.part").unlink()
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    record = {
        "source": URL,
        "downloaded_on": "2026-11-09",
        "archive": target.name,
        "size_bytes": target.stat().st_size,
        "sha256": digest.hexdigest(),
        "terms": "The official Penn Action page does not specify an explicit license; retain attribution and do not redistribute the archive.",
        "official_page": "https://dreamdragon.github.io/PennAction/",
    }
    (args.output_dir / "source.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
