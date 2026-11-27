"""多连接分块下载（支持断点续传 + md5 校验）。Zenodo 单连接只有 ~150KB/s，靠并发提速。

python tools/pdownload.py <url> <out_file> <md5> [--workers 16] [--chunk-mb 16]
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

_tl = threading.local()


def sess():
    """每个线程一个 Session；trust_env=False 绕过系统代理（代理下并发连接会 SSL EOF，直连可线性叠加）。"""
    if not hasattr(_tl, "s"):
        _tl.s = requests.Session()
        _tl.s.trust_env = False
    return _tl.s


def total_size(url):
    r = sess().get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60)
    r.close()
    return int(r.headers["Content-Range"].split("/")[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("md5")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=16)
    a = ap.parse_args()

    size = total_size(a.url)
    chunk = a.chunk_mb << 20
    chunks = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
    prog = a.out + ".progress"
    done = set(json.load(open(prog))) if os.path.exists(prog) else set()
    if not os.path.exists(a.out) or os.path.getsize(a.out) != size:
        with open(a.out, "wb") as f:
            f.truncate(size)
        done = set()
    todo = [c for c in chunks if c[0] not in done]
    print(f"{os.path.basename(a.out)}: {size/2**20:.0f} MB, {len(chunks)} chunks, {len(todo)} to go", flush=True)

    lock = threading.Lock()
    got = [0]
    t0 = time.time()

    def fetch(c):
        s, e = c
        for attempt in range(60):
            try:
                r = sess().get(a.url, headers={"Range": f"bytes={s}-{e}"}, timeout=60)
                if r.status_code != 206 or len(r.content) != e - s + 1:
                    raise IOError(f"bad response {r.status_code} len={len(r.content)}")
                with lock:
                    with open(a.out, "r+b") as f:
                        f.seek(s)
                        f.write(r.content)
                    done.add(s)
                    got[0] += e - s + 1
                    json.dump(sorted(done), open(prog, "w"))
                    el = time.time() - t0
                    print(f"  {len(done)}/{len(chunks)}  {got[0]/el/2**20:.2f} MB/s", flush=True)
                return
            except Exception as ex:
                print(f"  retry chunk {s} ({ex})", flush=True)
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"chunk {s} failed")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(fetch, todo))

    h = hashlib.md5()
    with open(a.out, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    ok = h.hexdigest() == a.md5
    print(f"md5 {'OK' if ok else 'MISMATCH ' + h.hexdigest()}", flush=True)
    if ok:
        os.remove(prog)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
