#!/usr/bin/env python3
"""Stage a nyra forced aligner Hub repo as an audio.cpp package.

Two repos are supported, at the revisions the port was validated against
(nyra-forced-aligner 0.3.2):

    nyralabs/nyra_forced_aligner_multilingual  e47c7261d070562039c03a83019d69bb0a8fe075
    nyralabs/nyra_forced_aligner_en            81b8439acf51471c5b084f1fb22c3ff418ff130d

Download one first, for example:

    hf download nyralabs/nyra_forced_aligner_multilingual \
        --revision e47c7261d070562039c03a83019d69bb0a8fe075 \
        --local-dir models/nyra_forced_aligner_multilingual

The multilingual repo keeps one model.npz per language and gzip-compressed
pronunciation data next to a shared XLS-R backbone. The English repo is one
WavLM-large model with its files at the top level. Both are staged to the
same layout: every included language's arrays in one languages.safetensors
(tensor names "<lang>.<array>"), one folder per language with its metadata
and expanded pronunciation data, languages.json, and the backbone under
backbone/ (WavLM tensors renamed to the fairseq names the audio.cpp WavLM
encoder reads). The staged directory loads directly as the safetensors
package and is the --root for audiocpp_gguf:

    audiocpp_gguf --input backbone=<staged>/backbone/model.safetensors \
        --input languages=<staged>/languages.safetensors --root <staged> \
        --family nyra_forced_aligner --model-spec model_specs/nyra_forced_aligner.json \
        --keep-type 'languages/*=orig' --type f16 --output nyra-forced-aligner-f16.gguf

Needs numpy and safetensors only.
"""
import argparse
import gzip
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

LANGUAGE_FILES = ("meta.json", "lexicon.txt", "g2p.json", "boundary_correction.json", "phone_map.json")
BACKBONE_FILES = ("config.json", "preprocessor_config.json", "README.md")
BACKBONE_DIR = "backbone"

# transformers WavLM names -> the fairseq names of the audio.cpp WavLM encoder.
WAVLM_RENAMES = (
    (r"^feature_extractor\.conv_layers\.(\d+)\.conv\.", r"feature_extractor.conv_layers.\1.0."),
    (r"^feature_extractor\.conv_layers\.(\d+)\.layer_norm\.", r"feature_extractor.conv_layers.\1.2."),
    (r"^feature_projection\.layer_norm\.", "layer_norm."),
    (r"^feature_projection\.projection\.", "post_extract_proj."),
    (r"^encoder\.pos_conv_embed\.conv\.", "encoder.pos_conv.0."),
    (r"\.attention\.rel_attn_embed\.", ".self_attn.relative_attention_bias."),
    (r"\.attention\.gru_rel_pos_linear\.", ".self_attn.grep_linear."),
    (r"\.attention\.gru_rel_pos_const$", ".self_attn.grep_a"),
    (r"\.attention\.", ".self_attn."),
    (r"(encoder\.layers\.\d+)\.layer_norm\.", r"\1.self_attn_layer_norm."),
    (r"\.feed_forward\.intermediate_dense\.", ".fc1."),
    (r"\.feed_forward\.output_dense\.", ".fc2."),
)
WAVLM_DROPPED = ("masked_spec_embed",)


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def wavlm_name(name: str) -> str:
    for pattern, replacement in WAVLM_RENAMES:
        name = re.sub(pattern, replacement, name)
    return name


def stage_backbone(src: Path, out: Path) -> None:
    dst = out / BACKBONE_DIR
    dst.mkdir(parents=True, exist_ok=True)
    for name in BACKBONE_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "wavlm":
        link_or_copy(src / "model.safetensors", dst / "model.safetensors")
        return
    tensors = {}
    with safe_open(str(src / "model.safetensors"), "np") as f:
        for name in f.keys():
            if name not in WAVLM_DROPPED:
                tensors[wavlm_name(name)] = f.get_tensor(name)
    save_file(tensors, str(dst / "model.safetensors"))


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


def multilingual_layout(source: Path, languages: str) -> tuple[Path, dict]:
    """(backbone dir, {code: (language dir, manifest entry)}) of the multilingual repo."""
    manifest = json.loads((source / "languages.json").read_text(encoding="utf-8"))
    wanted = [c.strip() for c in languages.split(",") if c.strip()]
    entries = manifest["languages"]
    codes = wanted or sorted(c for c, e in entries.items() if (source / e["path"] / "meta.json").exists())
    missing = [c for c in codes if c not in entries or not (source / entries[c]["path"] / "meta.json").exists()]
    if missing:
        raise SystemExit(f"languages not available in {source}: {', '.join(missing)}")
    if not codes:
        raise SystemExit("no language folders found")
    return source / manifest.get("backbone", "xlsr"), {c: (source / entries[c]["path"], dict(entries[c])) for c in codes}


def english_layout(source: Path, languages: str) -> tuple[Path, dict]:
    """The English WavLM repo: one model at the top level, backbone in meta.json's wavlm_model."""
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    if "wavlm_model" not in meta:
        raise SystemExit(f"{source}/meta.json names no wavlm_model; not a nyra forced aligner English repo")
    if languages and [c.strip() for c in languages.split(",") if c.strip()] != ["en"]:
        raise SystemExit("the English repo has language en only")
    return source / meta["wavlm_model"], {"en": (source, {"name": "English", "status": "ok"})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True,
                        help="local copy of the multilingual or the English Hub repo")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--languages", default="",
                        help="comma-separated language codes (default: every language folder present in --source)")
    args = parser.parse_args()

    if (args.source / "languages.json").exists():
        backbone, languages = multilingual_layout(args.source, args.languages)
    else:
        backbone, languages = english_layout(args.source, args.languages)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    stage_backbone(backbone, out)

    tensors: dict = {}
    staged = {}
    for code, (src, entry) in languages.items():
        stage_language(src, out / code, code, tensors)
        entry["path"] = code
        staged[code] = entry
    save_file(tensors, str(out / "languages.safetensors"))
    for name in ("LICENSE.md", "README.md"):
        if (args.source / name).exists():
            shutil.copy2(args.source / name, out / name)
    (out / "languages.json").write_text(json.dumps(
        {"backbone": BACKBONE_DIR, "languages": staged}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"staged {', '.join(languages)} -> {out} ({len(tensors)} language tensors)")


if __name__ == "__main__":
    main()
