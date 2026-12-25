"""Check all published X50 folders using the standard library only."""

import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def verify_manifest(manifest, base):
    checked = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = base / name
        if path.is_symlink() or path.resolve() != path or base not in path.parents:
            raise ValueError(f"校验路径无效 {name}")
        digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 校验失败 {path.relative_to(ROOT)}")
        checked.append(path)
    if not checked or len(checked) != len(set(checked)):
        raise ValueError(f"清单为空或有重复记录 {manifest}")
    return checked


def main():
    manifests = verify_manifest(HERE / "MANIFEST.sha256", ROOT)
    count = len(manifests)
    for manifest in manifests:
        folder = manifest.parent
        files = verify_manifest(manifest, folder)
        count += len(files)
        print(f"通过  {folder.relative_to(ROOT)}  {len(files)} 项")
    print(
        f"全部通过，共 {len(manifests)} 个目录、{count:,} 个文件（含各目录的校验清单）。"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
