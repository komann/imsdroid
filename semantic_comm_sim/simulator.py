#!/usr/bin/env python3
"""Complete semantic communication simulation system.

The simulator models a text semantic communication link without external
runtime dependencies.  It includes:

1. semantic source encoding from text to compact concept identifiers;
2. binary channel coding with checksum protection;
3. noisy channel models (BSC, AWGN, packet loss);
4. semantic decoding with synonym-aware reconstruction; and
5. communication/semantic quality metrics.

The implementation is intentionally deterministic when a seed is supplied, so
it can be used in repeatable experiments and CI tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
import zlib
from dataclasses import asdict, dataclass
from typing import Iterable, Protocol, Sequence

from .visualization import show_snr_sweep_window, write_html_report, write_snr_sweep_svg

_TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")

# Compact demonstration ontology.  Each row maps equivalent surface words to a
# single semantic concept.  Unknown words are still transmitted losslessly as
# literal concepts, so the simulator remains useful with arbitrary text.
_ONTOLOGY_GROUPS = [
    ("hello", "hi", "hey", "greetings"),
    ("car", "automobile", "vehicle", "auto"),
    ("phone", "mobile", "cellphone", "smartphone"),
    ("image", "picture", "photo", "photograph"),
    ("video", "movie", "clip"),
    ("send", "transmit", "deliver", "forward"),
    ("receive", "obtain", "get", "collect"),
    ("fast", "quick", "rapid", "speedy"),
    ("slow", "delayed", "late"),
    ("network", "link", "connection", "channel"),
    ("noise", "interference", "distortion"),
    ("quality", "fidelity", "clarity"),
    ("user", "client", "subscriber"),
    ("data", "information", "message", "payload"),
    ("important", "critical", "essential", "vital"),
    ("emergency", "urgent", "alarm", "alert"),
    ("doctor", "physician", "clinician"),
    ("patient", "sick", "case"),
    ("temperature", "heat", "fever"),
    ("normal", "stable", "regular"),
]

CANONICAL_BY_WORD: dict[str, str] = {
    word: group[0] for group in _ONTOLOGY_GROUPS for word in group
}
SYNONYMS_BY_CANONICAL: dict[str, tuple[str, ...]] = {
    group[0]: group for group in _ONTOLOGY_GROUPS
}


def tokenize(text: str) -> list[str]:
    """Tokenize input text into lowercase alphanumeric tokens."""
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def concept_for(token: str) -> str:
    """Return the ontology concept for a token, or a literal concept."""
    return CANONICAL_BY_WORD.get(token, token)


def bits_from_bytes(payload: bytes) -> list[int]:
    """Convert bytes to a big-endian bit list."""
    return [(byte >> offset) & 1 for byte in payload for offset in range(7, -1, -1)]


def bytes_from_bits(bits: Sequence[int]) -> bytes:
    """Convert a bit sequence to bytes, padding the final byte with zeros."""
    padded = list(bits)
    while len(padded) % 8:
        padded.append(0)
    return bytes(
        sum((padded[index + offset] & 1) << (7 - offset) for offset in range(8))
        for index in range(0, len(padded), 8)
    )


@dataclass(frozen=True)
class ChannelResult:
    """Output produced by a noisy channel."""

    bits: list[int]
    bit_errors: int
    dropped: bool = False


class Channel(Protocol):
    """Common interface for channel simulators."""

    def transmit(self, bits: Sequence[int], rng: random.Random) -> ChannelResult:
        """Transmit encoded bits through a channel."""


@dataclass(frozen=True)
class BSCChannel:
    """Binary symmetric channel with independent bit flips."""

    bit_error_rate: float

    def transmit(self, bits: Sequence[int], rng: random.Random) -> ChannelResult:
        if not 0.0 <= self.bit_error_rate <= 1.0:
            raise ValueError("bit_error_rate must be between 0 and 1")
        output: list[int] = []
        errors = 0
        for bit in bits:
            if rng.random() < self.bit_error_rate:
                output.append(1 - bit)
                errors += 1
            else:
                output.append(int(bit))
        return ChannelResult(output, errors)


@dataclass(frozen=True)
class AWGNChannel:
    """BPSK over additive white Gaussian noise channel.

    Bits are mapped with BPSK (0 -> +1, 1 -> -1).  The decision threshold is
    zero.  The `snr_db` value is interpreted as Eb/N0 in dB.
    """

    snr_db: float

    def transmit(self, bits: Sequence[int], rng: random.Random) -> ChannelResult:
        snr_linear = 10 ** (self.snr_db / 10.0)
        sigma = math.sqrt(1.0 / (2.0 * snr_linear))
        output: list[int] = []
        errors = 0
        for bit in bits:
            symbol = 1.0 if bit == 0 else -1.0
            received = symbol + rng.gauss(0.0, sigma)
            decoded = 0 if received >= 0.0 else 1
            output.append(decoded)
            errors += decoded != bit
        return ChannelResult(output, errors)


@dataclass(frozen=True)
class PacketLossChannel:
    """Wrapper channel that can drop a complete packet before transmission."""

    inner: Channel
    drop_probability: float

    def transmit(self, bits: Sequence[int], rng: random.Random) -> ChannelResult:
        if not 0.0 <= self.drop_probability <= 1.0:
            raise ValueError("drop_probability must be between 0 and 1")
        if rng.random() < self.drop_probability:
            return ChannelResult([], len(bits), dropped=True)
        return self.inner.transmit(bits, rng)


@dataclass(frozen=True)
class EncodedPacket:
    """Serializable source/channel packet."""

    payload_bits: list[int]
    concepts: list[str]
    original_token_count: int


class SemanticCodec:
    """Semantic encoder/decoder with lightweight checksum protection."""

    def encode(self, text: str) -> EncodedPacket:
        tokens = tokenize(text)
        concepts = [concept_for(token) for token in tokens]
        payload = json.dumps(
            {"concepts": concepts, "n": len(tokens)},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        checksum = zlib.crc32(payload).to_bytes(4, "big")
        length = len(payload).to_bytes(2, "big")
        return EncodedPacket(bits_from_bytes(length + checksum + payload), concepts, len(tokens))

    def decode(self, bits: Sequence[int]) -> list[str]:
        raw = bytes_from_bits(bits)
        if len(raw) < 6:
            return []
        length = int.from_bytes(raw[:2], "big")
        checksum = int.from_bytes(raw[2:6], "big")
        payload = raw[6 : 6 + length]
        if len(payload) != length or zlib.crc32(payload) != checksum:
            return []
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return []
        concepts = decoded.get("concepts", [])
        if not isinstance(concepts, list):
            return []
        return [str(concept) for concept in concepts]

    def reconstruct_text(self, concepts: Sequence[str]) -> str:
        """Render concepts as readable text using canonical ontology labels."""
        words = [SYNONYMS_BY_CANONICAL.get(concept, (concept,))[0] for concept in concepts]
        return " ".join(words)


def semantic_similarity(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    """Order-aware semantic F1 score between concept sequences."""
    if not reference and not hypothesis:
        return 1.0
    if not reference or not hypothesis:
        return 0.0
    ref_counts: dict[str, int] = {}
    for concept in reference:
        ref_counts[concept] = ref_counts.get(concept, 0) + 1
    overlap = 0
    for concept in hypothesis:
        available = ref_counts.get(concept, 0)
        if available:
            overlap += 1
            ref_counts[concept] = available - 1
    precision = overlap / len(hypothesis)
    recall = overlap / len(reference)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def unigram_bleu(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    """Simple BLEU-1 with brevity penalty for quick lexical comparison."""
    if not reference and not hypothesis:
        return 1.0
    if not reference or not hypothesis:
        return 0.0
    ref_counts: dict[str, int] = {}
    for token in reference:
        ref_counts[token] = ref_counts.get(token, 0) + 1
    clipped = 0
    for token in hypothesis:
        available = ref_counts.get(token, 0)
        if available:
            clipped += 1
            ref_counts[token] = available - 1
    precision = clipped / len(hypothesis)
    brevity = 1.0 if len(hypothesis) > len(reference) else math.exp(1 - len(reference) / len(hypothesis))
    return brevity * precision


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters controlling one simulation run."""

    channel: str = "awgn"
    snr_db: float = 6.0
    bit_error_rate: float = 0.01
    packet_loss: float = 0.0
    seed: int = 7


@dataclass(frozen=True)
class SimulationResult:
    """Metrics and decoded output for one transmitted sentence."""

    source_text: str
    reconstructed_text: str
    source_concepts: list[str]
    received_concepts: list[str]
    source_bits: int
    bit_errors: int
    bit_error_rate: float
    semantic_similarity: float
    lexical_bleu1: float
    packet_dropped: bool
    checksum_passed: bool


class SemanticSimulation:
    """End-to-end semantic communication simulator."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.codec = SemanticCodec()
        self.rng = random.Random(config.seed)
        base_channel: Channel
        if config.channel == "awgn":
            base_channel = AWGNChannel(config.snr_db)
        elif config.channel == "bsc":
            base_channel = BSCChannel(config.bit_error_rate)
        else:
            raise ValueError("channel must be 'awgn' or 'bsc'")
        self.channel: Channel = PacketLossChannel(base_channel, config.packet_loss)

    def transmit(self, text: str) -> SimulationResult:
        packet = self.codec.encode(text)
        channel_result = self.channel.transmit(packet.payload_bits, self.rng)
        received_concepts = self.codec.decode(channel_result.bits)
        reconstructed = self.codec.reconstruct_text(received_concepts)
        source_tokens = tokenize(text)
        reconstructed_tokens = tokenize(reconstructed)
        bit_error_rate = channel_result.bit_errors / len(packet.payload_bits) if packet.payload_bits else 0.0
        return SimulationResult(
            source_text=text,
            reconstructed_text=reconstructed,
            source_concepts=packet.concepts,
            received_concepts=received_concepts,
            source_bits=len(packet.payload_bits),
            bit_errors=channel_result.bit_errors,
            bit_error_rate=bit_error_rate,
            semantic_similarity=semantic_similarity(packet.concepts, received_concepts),
            lexical_bleu1=unigram_bleu(source_tokens, reconstructed_tokens),
            packet_dropped=channel_result.dropped,
            checksum_passed=bool(received_concepts) or not packet.concepts,
        )

    def batch(self, messages: Iterable[str]) -> list[SimulationResult]:
        return [self.transmit(message) for message in messages]


DEFAULT_MESSAGES = [
    "The doctor must send important patient data fast",
    "The network channel has noise but the image quality is stable",
    "Hello user please transmit the emergency message by mobile phone",
    "The vehicle should receive the payload without distortion",
]


def summarize(results: Sequence[SimulationResult]) -> dict[str, float]:
    """Aggregate simulation results into mean metrics."""
    if not results:
        return {
            "messages": 0.0,
            "mean_ber": 0.0,
            "mean_semantic_similarity": 0.0,
            "mean_bleu1": 0.0,
            "checksum_success_rate": 0.0,
            "packet_drop_rate": 0.0,
        }
    return {
        "messages": float(len(results)),
        "mean_ber": statistics.fmean(result.bit_error_rate for result in results),
        "mean_semantic_similarity": statistics.fmean(result.semantic_similarity for result in results),
        "mean_bleu1": statistics.fmean(result.lexical_bleu1 for result in results),
        "checksum_success_rate": statistics.fmean(result.checksum_passed for result in results),
        "packet_drop_rate": statistics.fmean(result.packet_dropped for result in results),
    }


def run_snr_sweep(
    messages: Sequence[str],
    snr_values: Sequence[float],
    packet_loss: float = 0.0,
    seed: int = 7,
) -> list[dict[str, float]]:
    """Run an AWGN SNR sweep and return aggregate metrics per SNR value."""
    rows: list[dict[str, float]] = []
    for index, snr_db in enumerate(snr_values):
        config = SimulationConfig(channel="awgn", snr_db=snr_db, packet_loss=packet_loss, seed=seed + index)
        results = SemanticSimulation(config).batch(messages)
        row = {"snr_db": float(snr_db)}
        row.update(summarize(results))
        rows.append(row)
    return rows


def _load_messages(path: str | None) -> list[str]:
    if not path:
        return DEFAULT_MESSAGES
    with open(path, "r", encoding="utf-8") as handle:
        messages = [line.strip() for line in handle if line.strip()]
    return messages or DEFAULT_MESSAGES


def _write_csv(path: str, rows: Sequence[dict[str, float]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Semantic communication simulation system")
    parser.add_argument("--messages", help="Optional UTF-8 text file with one message per line")
    parser.add_argument("--channel", choices=("awgn", "bsc"), default="awgn")
    parser.add_argument("--snr-db", type=float, default=6.0, help="AWGN Eb/N0 in dB")
    parser.add_argument("--ber", type=float, default=0.01, help="BSC bit error probability")
    parser.add_argument("--packet-loss", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--sweep",
        help="Comma-separated SNR values, for example: --sweep 0,2,4,6,8",
    )
    parser.add_argument("--csv", help="Write aggregate sweep/single-run metrics to CSV")
    parser.add_argument("--plot-svg", help="Write a pure-Python SVG chart for SNR sweep metrics")
    parser.add_argument("--html-report", help="Write a self-contained HTML report with chart and metrics")
    parser.add_argument("--gui", action="store_true", help="Open a Tkinter window for SNR sweep visualization")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a human table")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    messages = _load_messages(args.messages)
    if args.sweep:
        snr_values = [float(value.strip()) for value in args.sweep.split(",") if value.strip()]
        rows = run_snr_sweep(messages, snr_values, packet_loss=args.packet_loss, seed=args.seed)
        if args.csv:
            _write_csv(args.csv, rows)
        if args.plot_svg:
            write_snr_sweep_svg(args.plot_svg, rows)
        if args.html_report:
            write_html_report(args.html_report, rows)
        if args.gui:
            show_snr_sweep_window(rows)
        print(json.dumps(rows, ensure_ascii=False, indent=2) if args.json else _format_rows(rows))
        return 0

    config = SimulationConfig(
        channel=args.channel,
        snr_db=args.snr_db,
        bit_error_rate=args.ber,
        packet_loss=args.packet_loss,
        seed=args.seed,
    )
    results = SemanticSimulation(config).batch(messages)
    summary = summarize(results)
    if args.csv:
        _write_csv(args.csv, [summary])
    if args.plot_svg or args.html_report or args.gui:
        raise SystemExit("--plot-svg, --html-report, and --gui require --sweep SNR values")
    if args.json:
        print(json.dumps({"summary": summary, "results": [asdict(result) for result in results]}, ensure_ascii=False, indent=2))
    else:
        print(_format_results(results, summary))
    return 0


def _format_rows(rows: Sequence[dict[str, float]]) -> str:
    headers = list(rows[0].keys()) if rows else []
    lines = ["\t".join(headers)]
    for row in rows:
        lines.append("\t".join(f"{row[header]:.4f}" for header in headers))
    return "\n".join(lines)


def _format_results(results: Sequence[SimulationResult], summary: dict[str, float]) -> str:
    lines = ["Semantic communication simulation", "=" * 35]
    for index, result in enumerate(results, 1):
        lines.extend(
            [
                f"[{index}] source:        {result.source_text}",
                f"    reconstructed: {result.reconstructed_text or '<decode failed>'}",
                f"    BER={result.bit_error_rate:.4f} semantic={result.semantic_similarity:.4f} BLEU-1={result.lexical_bleu1:.4f}",
            ]
        )
    lines.append("-" * 35)
    for key, value in summary.items():
        lines.append(f"{key}: {value:.4f}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
