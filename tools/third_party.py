"""Write THIRD_PARTY_LICENSES.txt: the license texts of every Rust crate FlashQwen and hfget are built from.

The release binaries link these crates statically, and their licenses (MIT, BSD, Apache-2.0, ...) ask that their
notices travel with the binaries. The text comes from each crate's own LICENSE / COPYING / NOTICE files as cargo
downloaded them; a crate without such a file is listed with its SPDX license expression.

Usage: python tools/third_party.py   (run from anywhere; needs cargo and the crates downloaded, e.g. after a build)
"""
import json
import os
import subprocess
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
meta = json.loads(subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked"], cwd=root,
                                 capture_output=True, text=True, check=True).stdout)
members = set(meta["workspace_members"])
pkgs = {p["id"]: p for p in meta["packages"]}

# only crates reachable from the workspace through normal (not dev) dependencies, on any platform
nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
seen, stack = set(), list(members)
while stack:
    pid = stack.pop()
    for d in nodes[pid]["deps"]:
        if any(k["kind"] in (None, "build") for k in d["dep_kinds"]) and d["pkg"] not in seen:
            seen.add(d["pkg"])
            stack.append(d["pkg"])
deps = sorted((pkgs[i] for i in seen if i not in members), key=lambda p: (p["name"], p["version"]))

PREFIXES = ("license", "licence", "copying", "notice", "unlicense")
out = ["Third-party licenses",
       "====================",
       "",
       "FlashQwen's binaries include the following Rust crates. Their license texts follow.",
       ""]
out += [f"  {p['name']} {p['version']}  ({p.get('license') or 'see below'})" for p in deps]
missing = []
for p in deps:
    d = os.path.dirname(p["manifest_path"])
    files = sorted(f for f in os.listdir(d) if f.lower().startswith(PREFIXES) and os.path.isfile(os.path.join(d, f)))
    out += ["", "-" * 100, f"{p['name']} {p['version']}  ({p.get('license') or 'no SPDX expression'})"]
    if p.get("repository"):
        out.append(p["repository"])
    if not files:
        missing.append(p["name"])
        out.append(f"(no license file in the crate; licensed under {p.get('license')})")
    for f in files:
        with open(os.path.join(d, f), encoding="utf-8", errors="replace") as fh:
            out += ["", f"--- {f}", "", fh.read().strip()]

path = os.path.join(root, "THIRD_PARTY_LICENSES.txt")
with open(path, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(out) + "\n")
print(f"{path}: {len(deps)} crates, {os.path.getsize(path) / 1e3:.0f} KB; without a license file: {', '.join(missing) or 'none'}")
