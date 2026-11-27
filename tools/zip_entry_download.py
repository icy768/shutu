"""按条目从远程 zip 里直接取文件（Range 请求 + 中央目录），按优先级下载，支持续传和 CRC 校验。

动机：Zenodo 单连接 ~100KB/s，整包下载要几个小时，且钢筋包最大。按条目下载可以先拿到
Rebar/HBB，钢筋基线不必等全部 6.6GB。

python tools/zip_entry_download.py --out data/raw --workers 16
"""
import argparse
import io
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://zenodo.org/api/records/17165968/files/"
ZIPS = {  # 文件名 -> 大小
    "Rebar.zip": 4830360529,
    "Steel pipe.zip": 1056201390,
    "Square steel tube.zip": 730160512,
}
# 优先级：先各材料 HBB（基线用），再 Mask、OBB
PRIORITY = ["Rebar/HBB/", "Steel pipe/HBB/", "Square steel tube/HBB/",
            "Rebar/Mask/", "Steel pipe/Mask/", "Square steel tube/Mask/",
            "Rebar/OBB/", "Steel pipe/OBB/", "Square steel tube/OBB/"]

_tl = threading.local()


def sess():
    if not hasattr(_tl, "s"):
        _tl.s = requests.Session()
        _tl.s.trust_env = False  # 代理下并发会 SSL EOF，直连
    return _tl.s


def url_of(zname):
    return BASE + zname.replace(" ", "%20") + "/content"


def get_range(url, start, end, tries=60):
    for k in range(tries):
        try:
            r = sess().get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
            raise IOError(f"status={r.status_code} len={len(r.content)}")
        except Exception as ex:
            last = ex
            time.sleep(min(2 ** min(k, 5), 30))
    raise RuntimeError(f"range {start}-{end} failed: {last}")


def central_dir(zname):
    size = ZIPS[zname]
    tail = 4 << 20
    data = get_range(url_of(zname), size - tail, size - 1)

    class Tail(io.RawIOBase):
        def __init__(self):
            self.p = 0

        def seekable(self):
            return True

        def readable(self):
            return True

        def tell(self):
            return self.p

        def seek(self, o, w=0):
            self.p = o if w == 0 else (self.p + o if w == 1 else size + o)
            return self.p

        def readinto(self, b):
            off = self.p - (size - tail)
            if off < 0:
                raise IOError("central directory larger than tail")
            d = data[off:off + len(b)]
            b[:len(d)] = d
            self.p += len(d)
            return len(d)

    return [i for i in zipfile.ZipFile(Tail()).infolist() if not i.is_dir()]


def fetch_entry(zname, info, out_root):
    dst = out_root / info.filename
    if dst.exists() and dst.stat().st_size == info.file_size:
        return 0
    url = url_of(zname)
    start = info.header_offset
    # 本地头 30 字节 + 文件名 + extra（本地 extra 长度可能与中央目录不同，先多取 1KB，不够再补）
    raw = get_range(url, start, start + 30 + 1024 + info.compress_size - 1)
    sig, = struct.unpack("<I", raw[:4])
    assert sig == 0x04034B50, f"bad local header {info.filename}"
    n, e = struct.unpack("<HH", raw[26:30])
    off = 30 + n + e
    if off + info.compress_size > len(raw):  # extra 超出余量，补取
        raw = get_range(url, start, start + off + info.compress_size - 1)
    comp = raw[off:off + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        data = comp
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(comp)
    else:
        raise ValueError(f"unsupported compression {info.compress_type}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC or len(data) != info.file_size:
        raise IOError(f"CRC mismatch {info.filename}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dst)
    return info.compress_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", nargs="*", help="只下这些前缀，如 Rebar/HBB/")
    a = ap.parse_args()
    out_root = Path(a.out)

    jobs = []
    for z in ZIPS:
        for info in central_dir(z):
            jobs.append((z, info))
        print(f"{z}: central directory read", flush=True)
    prefixes = a.only or PRIORITY

    def rank(job):
        name = job[1].filename
        for k, p in enumerate(prefixes):
            if name.startswith(p):
                return k
        return len(prefixes)

    jobs = [j for j in jobs if rank(j) < len(prefixes) or not a.only]
    jobs.sort(key=lambda j: (rank(j), j[1].filename))

    # 按优先级分组顺序推进，组内并发；每组完成时打印一行，便于知道哪部分可用了
    t0 = time.time()
    total = 0
    for k, p in enumerate(prefixes + ["<other>"]):
        group = [j for j in jobs if rank(j) == k]
        if not group:
            continue
        gbytes = sum(j[1].compress_size for j in group)
        print(f"== {p}: {len(group)} files, {gbytes / 2**20:.0f} MB", flush=True)
        done = 0
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(fetch_entry, z, i, out_root): i for z, i in group}
            for f in as_completed(futs):
                try:
                    total += f.result()
                except Exception as e:
                    print(f"  FAIL {futs[f].filename}: {e}", flush=True)
                done += 1
                if done % 20 == 0 or done == len(group):
                    el = time.time() - t0
                    print(f"  {done}/{len(group)}  avg {total / el / 2**20:.2f} MB/s", flush=True)
        print(f"== DONE {p}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
