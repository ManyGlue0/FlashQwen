"""Package a release zip: flashqwen-<version>-<platform>/{flashqwen[.exe], hfget[.exe], README.md, LICENSE, NOTICE,
THIRD_PARTY_LICENSES.txt,
docs/*.md, docs/screenshot.png}, plus a .sha256 file next to it (sha256sum format).

Usage: python tools/package.py <target dir> <version> <platform> [out_dir]
  e.g. python tools/package.py target-allarch/release 0.1.0 windows-x64 dist
       python3 tools/package.py target-allarch/release 0.1.0 linux-x64 dist

The target dir holds the release binaries of a portable build (FLASHQWEN_CUDA_ARCHS=75,80,86,89,90,100,120). The
binaries keep their executable bit inside the zip (Unix permissions in the external attributes), so `unzip` on Linux
restores it. Only the standard library is used.
"""
import hashlib
import os
import sys
import zipfile

if len(sys.argv) < 4:
    sys.exit(__doc__)
bin_dir, version, platform = sys.argv[1:4]
out_dir = sys.argv[4] if len(sys.argv) > 4 else "dist"
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
exe = ".exe" if platform.startswith("windows") else ""
name = f"flashqwen-{version}-{platform}"
os.makedirs(out_dir, exist_ok=True)
zpath = os.path.join(out_dir, name + ".zip")

files = [
    (os.path.join(bin_dir, "flashqwen" + exe), "flashqwen" + exe, 0o755),
    (os.path.join(bin_dir, "hfget" + exe), "hfget" + exe, 0o755),
    (os.path.join(root, "README.md"), "README.md", 0o644),
    (os.path.join(root, "LICENSE"), "LICENSE", 0o644),
    (os.path.join(root, "NOTICE"), "NOTICE", 0o644),
    (os.path.join(root, "THIRD_PARTY_LICENSES.txt"), "THIRD_PARTY_LICENSES.txt", 0o644),
] + [
    (os.path.join(root, "docs", d), f"docs/{d}", 0o644)
    for d in ("SERVER.md", "PERFORMANCE.md", "DEVELOPMENT.md", "MODEL.md", "screenshot.png")
]
missing = [src for src, _, _ in files if not os.path.isfile(src)]
if missing:
    sys.exit("missing: " + ", ".join(missing))

with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for src, arc, mode in files:
        info = zipfile.ZipInfo.from_file(src, f"{name}/{arc}")
        info.external_attr = (0o100000 | mode) << 16  # regular file + permissions
        info.compress_type = zipfile.ZIP_DEFLATED
        with open(src, "rb") as f:
            z.writestr(info, f.read(), compresslevel=9)

h = hashlib.sha256()
with open(zpath, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
with open(zpath + ".sha256", "w", newline="\n") as f:
    f.write(f"{h.hexdigest()}  {os.path.basename(zpath)}\n")
print(f"{zpath}: {os.path.getsize(zpath) / 1e6:.1f} MB, sha256 {h.hexdigest()}")
