#!/usr/bin/env python3

import argparse
import random
import re
from pathlib import Path


def prepare(corpus_dir: Path, work_dir: Path, test_count: int, seed: int) -> None:
    corpus_dir = corpus_dir.resolve()
    work_dir = work_dir.resolve()
    if any(c.isspace() for c in str(corpus_dir)) or any(
        c.isspace() for c in str(work_dir)
    ):
        raise ValueError("Corpus and work directory paths must not contain whitespace")
    if test_count < 1:
        raise ValueError("test-count must be positive")

    entries = {}
    with (corpus_dir / "metadata.csv").open(encoding="utf-8") as metadata:
        for line_number, line in enumerate(metadata, 1):
            fields = line.rstrip("\r\n").split("|")
            if len(fields) != 4:
                raise ValueError(f"metadata.csv:{line_number}: expected four fields")
            utt_id = fields[0]
            phones = " ".join(fields[3].split())
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", utt_id):
                raise ValueError(f"metadata.csv:{line_number}: invalid utterance ID")
            if not phones:
                raise ValueError(f"metadata.csv:{line_number}: empty phonemes")
            if utt_id in entries:
                raise ValueError(f"metadata.csv:{line_number}: duplicate ID {utt_id}")
            wav = corpus_dir / "wavs" / f"{utt_id}.wav"
            if not wav.is_file():
                raise ValueError(f"metadata.csv:{line_number}: missing audio: {wav}")
            entries[utt_id] = (wav, phones)

    if len(entries) <= 2 * test_count:
        raise ValueError("Corpus must have more than twice test-count utterances")

    ids = sorted(entries)
    random.Random(seed).shuffle(ids)
    splits = {
        "dev": sorted(ids[:test_count]),
        "eval1": sorted(ids[test_count : 2 * test_count]),
        "tr_no_dev": sorted(ids[2 * test_count :]),
    }
    outputs = {}
    for name, split_ids in splits.items():
        directory = work_dir / "data" / name
        outputs[directory / "wav.scp"] = "".join(
            f"{utt_id} {entries[utt_id][0]}\n" for utt_id in split_ids
        )
        outputs[directory / "text"] = "".join(
            f"{utt_id} {entries[utt_id][1]}\n" for utt_id in split_ids
        )
        outputs[directory / "utt2spk"] = "".join(
            f"{utt_id} speaker\n" for utt_id in split_ids
        )
        outputs[directory / "spk2utt"] = f"speaker {' '.join(split_ids)}\n"

    for path, content in outputs.items():
        if path.parent.exists() and (
            not path.is_file() or path.read_text(encoding="utf-8") != content
        ):
            raise ValueError(
                f"Existing data differs or is incomplete: {path}. "
                "Use a new work directory."
            )
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    for name, split_ids in splits.items():
        print(f"{name}: {len(split_ids)} utterances")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Lina phonemes for JETS")
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()
    prepare(args.corpus_dir, args.work_dir, args.test_count, args.seed)


if __name__ == "__main__":
    main()
