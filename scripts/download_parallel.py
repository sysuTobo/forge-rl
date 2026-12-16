"""Resumable multi-threaded HTTP range downloader (stdlib only)."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time
import urllib.request


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range")
        if cr and "/" in cr:
            return int(cr.rsplit("/", 1)[1])
        cl = r.headers.get("Content-Length")
        if cl:
            return int(cl)
    raise RuntimeError(f"cannot determine size of {url}")


def fetch(url: str, start: int, end: int, retries: int = 8) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            return data
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"range {start}-{end} failed: {last}")


def download(url: str, dest: str, threads: int = 16):
    total = remote_size(url)
    if os.path.exists(dest) and os.path.getsize(dest) == total:
        print(f"skip {dest} ({total} bytes)", flush=True)
        return
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    with open(dest, "wb") as f:
        f.truncate(total)
    fd = os.open(dest, os.O_WRONLY)
    span = (total + threads - 1) // threads

    def part(i: int) -> int:
        start = i * span
        end = min(start + span, total) - 1
        if start >= total:
            return 0
        data = fetch(url, start, end)
        os.pwrite(fd, data, start)
        return len(data)

    t0 = time.time()
    try:
        with concurrent.futures.ThreadPoolExecutor(threads) as ex:
            got = sum(ex.map(part, range(threads)))
    finally:
        os.close(fd)
    dt = time.time() - t0
    print(f"{dest}: {got}/{total} bytes in {dt:.1f}s ({got/1e6/dt:.1f} MB/s)", flush=True)
    assert got == total, (got, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url-base", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    for name in args.files:
        download(args.url_base.rstrip("/") + "/" + name, os.path.join(args.dest, name), args.threads)


if __name__ == "__main__":
    main()
