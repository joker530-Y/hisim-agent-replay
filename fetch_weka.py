import concurrent.futures
import hashlib
import pathlib
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent / "data"
REV = "23f152f6f0f9399a85901b89a6458def0ef16729"
URL = f"https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/{REV}/traces.jsonl"
SHA = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"
SIZE = 1847151435
CHUNK = 8 * 1024**2


def fetch(i):
    a = i * CHUNK
    b = min(SIZE, a + CHUNK) - 1
    part = ROOT / f"{i:04}.part"
    if part.exists() and part.stat().st_size == b - a + 1:
        return
    for retry in range(7):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.headers.get("Content-Range") != f"bytes {a}-{b}/{SIZE}":
                    raise ValueError(str(r.headers.get("Content-Range")))
                d = r.read()
            if len(d) != b - a + 1:
                raise ValueError("short response")
            part.write_bytes(d)
            return
        except Exception as e:
            print(i, e, flush=True)
            if retry == 6:
                raise
            time.sleep(2**retry)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    ROOT.mkdir(exist_ok=True)
    dest = ROOT / "traces.jsonl"
    if dest.exists():
        if digest(dest) != SHA:
            raise ValueError("bad existing file")
        print("verified", SHA)
        return
    n = (SIZE + CHUNK - 1) // CHUNK
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        for i, _ in enumerate(pool.map(fetch, range(n))):
            if i % 10 == 0:
                print(i + 1, n, flush=True)
    tmp = ROOT / "traces.tmp"
    with tmp.open("wb") as f:
        for i in range(n):
            f.write((ROOT / f"{i:04}.part").read_bytes())
    if digest(tmp) != SHA:
        raise ValueError("bad file digest")
    tmp.replace(dest)
    print("verified", SHA)


if __name__ == "__main__":
    main()
