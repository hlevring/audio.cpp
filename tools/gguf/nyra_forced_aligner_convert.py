#!/usr/bin/env python3
"""Stage nyralabs/nyra_forced_aligner_multilingual as an audio.cpp package.

Written against Hub revision e47c7261d070562039c03a83019d69bb0a8fe075
(nyra-forced-aligner 0.3.2). Download that revision first, for example:

    hf download nyralabs/nyra_forced_aligner_multilingual \
        --revision e47c7261d070562039c03a83019d69bb0a8fe075 \
        --local-dir models/nyra_forced_aligner_multilingual

The Hub repo keeps one model.npz per language and gzip-compressed pronunciation
data. The staged directory holds every included language's arrays in one
languages.safetensors (tensor names "<lang>.<array>"), the pronunciation data as
sorted TSV files, and the shared XLS-R backbone under xlsr/. It loads directly as
the safetensors package and is the --root for audiocpp_gguf:

    audiocpp_gguf --input backbone=<staged>/xlsr/model.safetensors \
        --input languages=<staged>/languages.safetensors --root <staged> \
        --family nyra_forced_aligner --model-spec model_specs/nyra_forced_aligner.json \
        --keep-type 'languages/*=orig' --type f16 --output nyra-forced-aligner-f16.gguf

Japanese segments words with MeCab over UniDic, as the reference does with
fugashi + unidic-lite. The compiled unidic-lite 1.0.8 dictionary (UniDic 2.1.2,
used under its BSD licence option) is staged as "ja.mecab_*" tensors plus
ja/mecab.json and ja/LICENSE.unidic. Point --unidic-dir at its dicdir, or install
unidic-lite==1.0.8 so it is found automatically.

Needs numpy and safetensors only.
"""
import argparse
import csv
import gzip
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

LANGUAGE_FILES = ("meta.json", "lexicon.txt", "g2p.json", "boundary_correction.json", "phone_map.json")
BACKBONE_FILES = ("config.json", "preprocessor_config.json", "README.md")

# fugashi's UnidicFeatures26: pos1 is field 0, pron field 9.
UNIDIC_POS1 = 0
UNIDIC_PRON = 9
MECAB_POS_CLASSES = {"補助記号": 1, "記号": 1, "空白": 2}  # anything else: 0 (Other)
MECAB_MAX_GROUPING_SIZE = 24


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_maybe_gzip(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def check_tsv_key(key: str, value: str) -> None:
    if any(c in key for c in "\t\n\r") or any(c in value for c in "\t\n\r"):
        raise SystemExit(f"pronunciation entry {key!r} contains a tab or line break")


def write_tsv(rows: dict, path: Path) -> None:
    """Sorted by code point, which is the byte order of UTF-8, so the runtime can binary-search it."""
    for key, value in rows.items():
        check_tsv_key(key, value)
    path.write_text("".join(f"{k}\t{rows[k]}\n" for k in sorted(rows)), encoding="utf-8", newline="\n")


def stage_nst_lexicon(data: bytes, path: Path) -> None:
    rows = {}
    for line in data.decode("utf-8").splitlines():
        if not line:
            continue
        key, sep, value = line.partition("\t")
        if not sep:
            raise SystemExit(f"{path.name}: line without a tab: {line!r}")
        rows[key] = value
    write_tsv(rows, path)


def stage_german_dictionary(data: bytes, path: Path) -> None:
    """GermanPhonemizer.lookup: the first alternative when an entry lists several."""
    rows = {}
    for word, entry in json.loads(data.decode("utf-8")).items():
        phones = entry[0] if entry and isinstance(entry[0], list) else entry
        if any(not p or " " in p for p in phones):
            raise SystemExit(f"German dictionary entry {word!r} has a phone with a space: {phones!r}")
        rows[word] = " ".join(phones)
    write_tsv(rows, path)


class MecabDic:
    """A compiled MeCab dictionary file (sys.dic / unk.dic): Darts double array, token table, feature strings."""

    def __init__(self, path: Path):
        data = path.read_bytes()
        _magic, _version, _type, _lexsize, _lsize, _rsize, dsize, tsize, fsize, _dummy = struct.unpack_from("<10I", data, 0)
        charset = data[40:72].split(b"\0")[0].decode().lower().replace("-", "")
        if charset != "utf8":
            raise SystemExit(f"{path}: MeCab dictionary charset is {charset!r}, expected UTF-8")
        off = 72
        darts = np.frombuffer(data, dtype=np.dtype([("base", "<i4"), ("check", "<u4")]), count=dsize // 8, offset=off)
        off += dsize
        self.tokens = np.frombuffer(data, dtype=np.dtype([("lc", "<u2"), ("rc", "<u2"), ("posid", "<u2"),
                                                          ("wcost", "<i2"), ("feature", "<u4"), ("compound", "<u4")]),
                                    count=tsize // 16, offset=off)
        off += tsize
        self.features = data[off:off + fsize]
        if int(darts["check"].max()) >= 2**31:
            raise SystemExit(f"{path}: Darts check value does not fit int32")
        self.darts = np.stack([darts["base"], darts["check"].astype(np.int32)], axis=1).astype(np.int32)

    def exact(self, key: bytes):
        """Darts exactMatchSearch: the value for `key`, or None."""
        base, check = self.darts[:, 0], self.darts[:, 1]
        b = int(base[0])
        for c in key:
            p = b + c + 1
            if p < len(check) and b == int(check[p]):
                b = int(base[p])
            else:
                return None
        n = int(base[b])
        return -n - 1 if b == int(check[b]) and n < 0 else None

    def feature(self, offset: int) -> str:
        return self.features[offset:self.features.index(b"\0", offset)].decode("utf-8")


def mecab_features(raw: str):
    """(pron or None, pos class) the way fugashi reads a UniDic feature string."""
    fields = next(csv.reader([raw])) if '"' in raw else raw.split(",")
    pron = fields[UNIDIC_PRON] if len(fields) > UNIDIC_PRON else None
    return (None if not pron or pron == "*" else pron), MECAB_POS_CLASSES.get(fields[UNIDIC_POS1], 0)


def mecab_entry_tensors(dic: MecabDic, prons: dict):
    for name in ("lc", "rc"):
        if int(dic.tokens[name].max()) >= 2**15:
            raise SystemExit(f"MeCab {name} id does not fit int16")
    entries = np.stack([dic.tokens["lc"].astype(np.int16), dic.tokens["rc"].astype(np.int16),
                        dic.tokens["wcost"]], axis=1).astype(np.int16)
    features = np.empty((len(dic.tokens), 2), dtype=np.int32)
    cache = {}
    for i, offset in enumerate(dic.tokens["feature"].tolist()):
        if offset not in cache:
            pron, pos = mecab_features(dic.feature(offset))
            cache[offset] = (-1 if pron is None else prons.setdefault(pron, len(prons)), pos)
        features[i] = cache[offset]
    return entries, features


def stage_mecab(dicdir: Path, dst: Path, code: str, tensors: dict) -> None:
    sys_dic = MecabDic(dicdir / "sys.dic")
    unk_dic = MecabDic(dicdir / "unk.dic")
    prons: dict = {}
    prefix = f"{code}.mecab"
    tensors[f"{prefix}_darts"] = sys_dic.darts
    tensors[f"{prefix}_entries"], tensors[f"{prefix}_features"] = mecab_entry_tensors(sys_dic, prons)
    tensors[f"{prefix}_unknown_entries"], tensors[f"{prefix}_unknown_features"] = mecab_entry_tensors(unk_dic, prons)

    matrix = (dicdir / "matrix.bin").read_bytes()
    left_size, right_size = struct.unpack_from("<2H", matrix, 0)
    tensors[f"{prefix}_matrix"] = np.frombuffer(matrix, dtype="<i2", count=left_size * right_size,
                                                offset=4).reshape(right_size, left_size).copy()

    char = (dicdir / "char.bin").read_bytes()
    n = struct.unpack_from("<I", char, 0)[0]
    names = [char[4 + 32 * i:4 + 32 * (i + 1)].split(b"\0")[0].decode() for i in range(n)]
    tensors[f"{prefix}_char_info"] = np.frombuffer(char, dtype="<u4", count=0xFFFF, offset=4 + 32 * n).view(np.int32).copy()
    categories = []
    for name in names:
        value = unk_dic.exact(name.encode())
        categories.append({"name": name, "unknown": [0, 0] if value is None else [value >> 8, value & 0xFF]})

    dist = sorted(dicdir.resolve().parent.parent.glob("unidic_lite-*.dist-info"))
    package = "unidic-lite " + dist[-1].name[len("unidic_lite-"):-len(".dist-info")] if dist else "unidic-lite"
    unidic = (dicdir / "version").read_text(encoding="utf-8").strip() if (dicdir / "version").exists() else "?"
    (dst / "mecab.json").write_text(json.dumps({
        "source": f"{package} (UniDic {unidic}), BSD licence option, see LICENSE.unidic",
        "left_size": left_size, "right_size": right_size, "max_grouping_size": MECAB_MAX_GROUPING_SIZE,
        "categories": categories, "prons": list(prons),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy2(dicdir / "BSD", dst / "LICENSE.unidic")


def default_unidic_dir():
    try:
        import unidic_lite
    except ImportError:
        return None
    return Path(unidic_lite.DICDIR)


def stage_language(src: Path, dst: Path, code: str, tensors: dict, unidic_dir) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in LANGUAGE_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    g2p_kind = (json.loads((src / "meta.json").read_text(encoding="utf-8")).get("g2p") or {}).get("kind")
    g2p_path = dst / "g2p.json"
    if g2p_path.exists():
        cfg = json.loads(g2p_path.read_text(encoding="utf-8"))
        for key, stage in (("lexicon", stage_nst_lexicon), ("dictionary", stage_german_dictionary)):
            name = cfg.get(key)
            if not name:
                continue
            plain = name.split(".")[0] + ".tsv"
            stage(read_maybe_gzip(src / name), dst / plain)
            cfg[key] = plain
        g2p_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    if g2p_kind == "japanese":
        if unidic_dir is None or not (Path(unidic_dir) / "sys.dic").exists():
            raise SystemExit("Japanese needs the compiled UniDic dictionary: pass --unidic-dir "
                             "(the unidic-lite 1.0.8 dicdir) or pip install unidic-lite==1.0.8")
        stage_mecab(Path(unidic_dir), dst, code, tensors)
    npz = np.load(src / "model.npz")
    for name in npz.files:
        tensors[f"{code}.{name}"] = np.ascontiguousarray(npz[name])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="local copy of the multilingual Hub repo")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--languages", default="",
                        help="comma-separated language codes (default: every language folder present in --source)")
    parser.add_argument("--unidic-dir", type=Path, default=default_unidic_dir(),
                        help="unidic-lite 1.0.8 dicdir for Japanese (default: the installed unidic_lite package)")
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
        stage_language(args.source / entry["path"], out / code, code, tensors, args.unidic_dir)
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
