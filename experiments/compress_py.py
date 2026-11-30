"""Exact Python reference implementation of Birdsong Smaz dictionary compressor.

Implements SPEC.md Section 3 using packages/core/src/smaz_table.json:
- Codebook indices 0..253 -> table substring UTF-8 bytes
- 254 + 1 literal byte
- 255 + 1-byte length (1..255) + N literal bytes
"""

from __future__ import annotations

import json
from pathlib import Path

_DEFAULT_TABLE_PATH = (
    Path(__file__).resolve().parent.parent / "packages" / "core" / "src" / "smaz_table.json"
)


def load_smaz_table(path: Path | str = _DEFAULT_TABLE_PATH) -> list[bytes]:
    """Load the 254-entry Smaz dictionary as UTF-8 byte strings."""
    with open(path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    if len(entries) != 254:
        raise ValueError(f"Expected 254 Smaz table entries, got {len(entries)}")
    return [entry.encode("utf-8") for entry in entries]


SMAZ_TABLE: list[bytes] = load_smaz_table()
_SMAZ_MAP: dict[bytes, int] = {entry: idx for idx, entry in enumerate(SMAZ_TABLE)}
_MAX_ENTRY_LEN: int = max(len(entry) for entry in SMAZ_TABLE)


def _flush_verbatim(out: bytearray, verbatim: bytearray) -> None:
    """Flush accumulated unmatched literal bytes using 254/255 escapes."""
    if not verbatim:
        return
    offset = 0
    while offset < len(verbatim):
        chunk = verbatim[offset : offset + 255]
        if len(chunk) == 1:
            out.append(254)
            out.append(chunk[0])
        else:
            out.append(255)
            out.append(len(chunk))
            out.extend(chunk)
        offset += len(chunk)
    verbatim.clear()


def smaz_compress(data: bytes) -> bytes:
    """Compress arbitrary bytes using the Birdsong Smaz codebook (0..253, 254, 255)."""
    out = bytearray()
    verbatim = bytearray()
    n = len(data)
    i = 0

    while i < n:
        matched_idx = -1
        matched_len = 0
        max_len = min(_MAX_ENTRY_LEN, n - i)
        for length in range(max_len, 0, -1):
            idx = _SMAZ_MAP.get(data[i : i + length])
            if idx is not None:
                matched_idx = idx
                matched_len = length
                break

        if matched_idx >= 0:
            _flush_verbatim(out, verbatim)
            out.append(matched_idx)
            i += matched_len
        else:
            verbatim.append(data[i])
            i += 1
            if len(verbatim) == 255:
                _flush_verbatim(out, verbatim)

    _flush_verbatim(out, verbatim)
    return bytes(out)


def smaz_decompress(data: bytes) -> bytes:
    """Decompress bytes produced by smaz_compress."""
    out = bytearray()
    n = len(data)
    i = 0

    while i < n:
        code = data[i]
        i += 1
        if code < 254:
            out.extend(SMAZ_TABLE[code])
        elif code == 254:
            if i >= n:
                raise ValueError("Truncated Smaz literal byte (254)")
            out.append(data[i])
            i += 1
        else:
            if i >= n:
                raise ValueError("Truncated Smaz literal run length (255)")
            run_len = data[i]
            i += 1
            if run_len == 0 or i + run_len > n:
                raise ValueError(f"Invalid Smaz literal run length: {run_len}")
            out.extend(data[i : i + run_len])
            i += run_len

    return bytes(out)


def compress_payload(text: str) -> tuple[bytes, bool]:
    """Compress UTF-8 text if Smaz saves bytes; returns (payload_bytes, is_compressed)."""
    raw = text.encode("utf-8")
    compressed = smaz_compress(raw)
    if len(compressed) < len(raw):
        return compressed, True
    return raw, False


def decompress_payload(payload: bytes, is_compressed: bool) -> str:
    """Decompress (if flagged) and decode UTF-8 payload."""
    raw = smaz_decompress(payload) if is_compressed else payload
    return raw.decode("utf-8")


SAMPLE_STRINGS: list[str] = [
    "",
    "hi",
    "meet at 7pm near the station",
    "This is a standard English sentence that should compress well.",
    "The quick brown fox jumps over the lazy dog.",
    "ALL CAPS MESSAGE WITH NUMBERS 1234567890!",
    "http://example.com/path?a=1&b=2",
    "Can we reschedule the call to tomorrow at 3:30pm?",
    "Check out this key: sk-1234567890abcdef",
    "Running late, grab me an oat latte please",
    "Don't forget the keys on the kitchen counter.",
    "Meet at Gate 4B — flight leaves at 08:15",
    "Emoji test 🚀🔥✨ café naïve résumé",
    "a" * 300,  # forces >255 literal-free or long run
    "Z" * 260,  # forces >255 literal run (255 + remainder)
    "0123456789" * 30,  # 300 unmatched digits
    "xYz" * 10,
    "I think the server deployment finished without any errors.",
    "Please send the report before Friday afternoon.",
    "Just saw the strangest cloud formation over downtown today.",
]


def verify_roundtrip(samples: list[str] = SAMPLE_STRINGS) -> list[dict]:
    """Verify bit-for-bit Smaz round-trip across sample strings."""
    results = []
    for s in samples:
        raw = s.encode("utf-8")
        comp = smaz_compress(raw)
        dec = smaz_decompress(comp)
        assert dec == raw, f"Round-trip failed for {s!r}: {dec!r} != {raw!r}"
        payload, flag = compress_payload(s)
        assert decompress_payload(payload, flag) == s
        results.append(
            {
                "text": s,
                "raw_bytes": len(raw),
                "compressed_bytes": len(comp),
                "selected_bytes": len(payload),
                "used_compression": flag,
                "ratio": (len(comp) / len(raw)) if len(raw) > 0 else 1.0,
            }
        )
    return results


if __name__ == "__main__":
    rows = verify_roundtrip()
    print(f"Verified {len(rows)} sample strings (100% round-trip exact).")
    for i, r in enumerate(rows, 1):
        preview = r["text"][:45] + ("..." if len(r["text"]) > 45 else "")
        print(
            f"{i:2d}. raw={r['raw_bytes']:3d}B smaz={r['compressed_bytes']:3d}B "
            f"used={'smaz' if r['used_compression'] else 'raw ':4s} "
            f"ratio={r['ratio']:.2f} | {preview!r}"
        )
