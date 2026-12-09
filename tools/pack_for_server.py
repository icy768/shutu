"""把代码（git HEAD）+ data/yolo_r1280 + weights 打成一个 tar，用于上传到云服务器。

python tools/pack_for_server.py            # -> upload/shutu_server.tar

不压缩（图片本身是 JPEG，压缩几乎没收益）；跳过 Ultralytics 生成的 *.cache。
代码取自 git HEAD，所以打包前先提交；未提交的改动不会进包。
"""
import io
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "upload" / "shutu_server.tar"


def main():
    OUT.parent.mkdir(exist_ok=True)
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
    if dirty.strip():
        print("!! 有未提交的改动，不会进包：\n" + dirty)
    code = subprocess.check_output(["git", "archive", "--format=tar", "--prefix=shutu/", "HEAD"], cwd=ROOT)
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()

    n = 0
    with tarfile.open(OUT, "w") as tar:
        with tarfile.open(fileobj=io.BytesIO(code)) as src:
            for m in src.getmembers():
                tar.addfile(m, src.extractfile(m) if m.isfile() else None)
        for sub in ["data/yolo_r1280", "weights"]:
            for p in sorted((ROOT / sub).rglob("*")):
                if p.is_file() and p.suffix != ".cache":
                    tar.add(p, arcname="shutu/" + p.relative_to(ROOT).as_posix())
                    n += 1
        info = tarfile.TarInfo("shutu/PACKED_FROM.txt")
        txt = f"git {head}\n".encode()
        info.size = len(txt)
        tar.addfile(info, io.BytesIO(txt))
    print(f"code @ {head} + {n} data/weight files -> {OUT} ({OUT.stat().st_size / 2**30:.2f} GB)")


if __name__ == "__main__":
    main()
