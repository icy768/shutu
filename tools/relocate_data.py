"""数据搬到别的机器后，改写列表里的绝对路径并生成新配置。

列表里存的是绝对路径（如 D:/shutu/data/yolo_r1280/images/rebar/x.jpg），换机器后要改。

python tools/relocate_data.py                       # 默认：本仓库下的 data/yolo_r1280 -> configs/server/
python tools/relocate_data.py --data /hy-tmp/shutu/data/yolo_r1280
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "yolo_r1280"), help="含 images/ labels/ lists/ 的目录")
    ap.add_argument("--src-configs", default=str(ROOT / "configs" / "r1280"))
    ap.add_argument("--out-configs", default=str(ROOT / "configs" / "server"))
    a = ap.parse_args()
    data = Path(a.data).resolve()
    new = data.as_posix()

    missing = 0
    for lst in sorted((data / "lists").glob("*.txt")):
        lines = [l.strip() for l in lst.read_text(encoding="utf-8").splitlines() if l.strip()]
        fixed = [new + "/images/" + l.split("/images/", 1)[1] for l in lines]
        missing += sum(not Path(f).exists() for f in fixed)
        lst.write_text("\n".join(fixed) + "\n", encoding="utf-8")
    for c in sorted(data.rglob("*.cache")):  # 旧机器的标签缓存里是旧路径
        c.unlink()

    out = Path(a.out_configs)
    out.mkdir(parents=True, exist_ok=True)
    for y in sorted(Path(a.src_configs).glob("*.yaml")):
        lines = y.read_text(encoding="utf-8").splitlines()
        lines = [f"path: {new}" if l.startswith("path:") else l for l in lines]
        (out / y.name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"lists -> {new}/lists, configs -> {out}; missing images: {missing}")
    if missing:
        raise SystemExit("!! 有列表里的图片找不到，检查解压位置")


if __name__ == "__main__":
    main()
