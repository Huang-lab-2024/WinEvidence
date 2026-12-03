"""Restore the two large gzip-compressed data files and verify their SHA-256."""

import argparse
import gzip
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = (
    {
        "archive": "data/raw/pubtator.xml.gz",
        "output": "data/raw/pubtator.xml",
        "sha256": "cd70bf2f4c6d289faf632d9b3e07c5ebabf5233216b79bd75fc7c21bd7530881",
    },
    {
        "archive": "data/lexicons/variant_alias.json.gz",
        "output": "data/lexicons/variant_alias.json",
        "sha256": "4fde1c68bd1edea735b3fc79c2213660c820631114529267579e2fd7e38644ae",
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def restore(item: dict, overwrite: bool) -> None:
    archive = ROOT / item["archive"]
    output = ROOT / item["output"]
    expected = item["sha256"]

    if not archive.is_file():
        raise RuntimeError(f"缺少压缩包：{archive.relative_to(ROOT)}")

    if output.exists() and not overwrite:
        if sha256(output) == expected:
            print(f"已存在且校验通过，跳过：{output.relative_to(ROOT)}")
            return
        raise RuntimeError(
            f"目标文件已存在但内容不一致：{output.relative_to(ROOT)}\n"
            "如确认要替换，请运行：python prepare_data.py --overwrite"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        print(f"正在还原：{output.relative_to(ROOT)}")
        with gzip.open(archive, "rb") as source, temporary.open("wb") as target:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                target.write(chunk)

        actual = sha256(temporary)
        if actual != expected:
            raise RuntimeError(
                f"SHA-256 校验失败：{output.relative_to(ROOT)}\n"
                f"预期：{expected}\n实际：{actual}"
            )

        os.replace(temporary, output)
        print(f"还原并校验成功：{output.relative_to(ROOT)}")
    except (gzip.BadGzipFile, EOFError) as error:
        raise RuntimeError(
            f"压缩包无效或不完整：{archive.relative_to(ROOT)}\n"
            "如果该文件由 Git LFS 管理，请先运行：git lfs pull"
        ) from error
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在的原始数据文件（默认不覆盖内容不一致的文件）",
    )
    args = parser.parse_args()
    for item in FILES:
        restore(item, args.overwrite)
    print("全部数据已就绪。")


if __name__ == "__main__":
    main()
