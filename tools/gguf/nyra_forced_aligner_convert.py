#!/usr/bin/env python3
"""Stage nyralabs/nyra_forced_aligner_multilingual as an audio.cpp package.

Written against Hub revision e47c7261d070562039c03a83019d69bb0a8fe075
(nyra-forced-aligner 0.3.2). Download that revision first, for example:

    hf download nyralabs/nyra_forced_aligner_multilingual \
        --revision e47c7261d070562039c03a83019d69bb0a8fe075 \
        --local-dir models/nyra_forced_aligner_multilingual

The Hub repo keeps one model.npz per language and gzip-compressed pronunciation
data. The staged directory holds every included language's arrays in one
languages.safetensors (tensor names "<lang>.<array>"), the gzip files expanded,
and the shared XLS-R backbone under xlsr/. It loads directly as the safetensors
package and is the --root for audiocpp_gguf:

    audiocpp_gguf --input backbone=<staged>/xlsr/model.safetensors \
        --input languages=<staged>/languages.safetensors --root <staged> \
        --family nyra_forced_aligner --model-spec model_specs/nyra_forced_aligner.json \
        --keep-type 'languages/*=orig' --type f16 --output nyra-forced-aligner-f16.gguf

Needs numpy and safetensors only.
"""
import argparse
import gzip
import json
import os
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

LANGUAGE_FILES = ("meta.json", "lexicon.txt", "g2p.json", "boundary_correction.json", "phone_map.json")
BACKBONE_FILES = ("config.json", "preprocessor_config.json", "README.md")


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_language(src: Path, dst: Path, code: str, tensors: dict) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in LANGUAGE_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    g2p_path = dst / "g2p.json"
    if g2p_path.exists():
        cfg = json.loads(g2p_path.read_text(encoding="utf-8"))
        for key in ("lexicon", "dictionary"):
            name = cfg.get(key)
            if not name:
                continue
            data = src / name
            if name.endswith(".gz"):
                plain = name[:-3]
                with gzip.open(data, "rb") as f_in, open(dst / plain, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
                cfg[key] = plain
            else:
                shutil.copy2(data, dst / name)
        g2p_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    npz = np.load(src / "model.npz")
    for name in npz.files:
        tensors[f"{code}.{name}"] = np.ascontiguousarray(npz[name])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="local copy of the multilingual Hub repo")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--languages", default="",
                        help="comma-separated language codes (default: every language folder present in --source)")
    args = parser.parse_args()

    manifest = json.loads((args.source / "languages.json").read_text(encoding="utf-8"))
    wanted = [c.strip() for c in args.languages.split(",") if c.strip()]
    entries = manifest["languages"]
    codes = wanted or sorted(c for c, e in entries.items() if (args.source / e["path"] / "meta.json").exists())
    missing = [c for c in codes if c not in entries or not (args.source / entries[c]["path"] / "meta.json").exists()]
    if missing:
        raise SystemExit(f"languages not available in {args.source}: {', '.join(missing)}")
    if not codes:
        raise SystemExit("no language folders found")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    backbone = args.source / manifest.get("backbone", "xlsr")
    (out / "xlsr").mkdir(parents=True, exist_ok=True)
    for name in BACKBONE_FILES:
        if (backbone / name).exists():
            shutil.copy2(backbone / name, out / "xlsr" / name)
    link_or_copy(backbone / "model.safetensors", out / "xlsr" / "model.safetensors")

    tensors: dict = {}
    staged = {}
    for code in codes:
        entry = dict(entries[code])
        stage_language(args.source / entry["path"], out / code, code, tensors)
        entry["path"] = code
        staged[code] = entry
    save_file(tensors, str(out / "languages.safetensors"))
    for name in ("LICENSE.md", "README.md"):
        if (args.source / name).exists():
            shutil.copy2(args.source / name, out / name)
    (out / "languages.json").write_text(json.dumps(
        {"backbone": "xlsr", "languages": staged}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"staged {', '.join(codes)} -> {out} ({len(tensors)} language tensors)")


if __name__ == "__main__":
    main()
