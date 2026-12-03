"""Run with python -m measure from experiments/exp1, or as a package module.

Each trial shares one random payload across all conditions. For a given
trial and fault level the model restarts from the same RNG seed for every
configuration. Configurations share a block width and payload size. Product
checks add physical rows, so each configuration reports its own denominators.

Cell errors are Boolean disagreements over all physical cells. A dropout is
observed as blank, contributing 32 cell errors per dropped block. Block
errors are wrong ranks returned by the reader, divided by all physical
blocks. Erasures use the same denominator and are counted separately. These
three rates are measured before decoding. Outcome rates use all trials.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path
from random import Random

if __package__:
    from . import faults, interleave, tanec_cells, tanec_core
else:
    import faults
    import interleave
    import tanec_cells
    import tanec_core

BLOCK_COLS = 6
PAYLOAD_BYTES = 127
DEFAULT_TRIALS = 200
DEFAULT_BIAS_PAYLOADS = 256

FAULT_LEVELS = (
    ("random_flips", faults.random_flips, ({"p": 0.0005}, {"p": 0.002}, {"p": 0.01})),
    ("same_count_swaps", faults.same_count_swaps, ({"blocks": 1}, {"blocks": 2}, {"blocks": 4})),
    ("rectangular_stain", faults.rectangular_stain, (
        {"height": 8, "width": 8, "q": 0.8}, {"height": 16, "width": 16, "q": 0.8},
    )),
    ("circular_stain", faults.circular_stain, ({"radius": 4, "q": 0.8}, {"radius": 8, "q": 0.8})),
    ("vertical_scratch", faults.scratch, (
        {"orientation": "vertical", "width": 1}, {"orientation": "vertical", "width": 2},
    )),
    ("horizontal_scratch", faults.scratch, (
        {"orientation": "horizontal", "width": 1}, {"orientation": "horizontal", "width": 2},
    )),
    ("block_dropout", faults.block_dropout, (
        {"height": 1, "width": 1}, {"height": 1, "width": 3}, {"height": 2, "width": 2},
    )),
)


@dataclass
class Counts:
    trials: int = 0
    successes: int = 0
    explicit_failures: int = 0
    false_accepts: int = 0
    cell_errors: int = 0
    cells: int = 0
    block_errors: int = 0
    erasures: int = 0
    blocks: int = 0

    def record_observation(
        self, original_cells: tanec_cells.CellGrid, observed_cells: tanec_cells.CellGrid,
        original_ranks: list[int], observed_ranks: list[int | None],
    ) -> None:
        self.trials += 1
        self.cells += len(original_ranks) * tanec_core.CELL_COUNT
        self.blocks += len(original_ranks)
        self.cell_errors += sum(
            original != observed
            for before, after in zip(original_cells, observed_cells)
            for original, observed in zip(before, after)
        )
        self.block_errors += sum(
            received is not None and received != original
            for original, received in zip(original_ranks, observed_ranks)
        )

    def report(self) -> dict:
        return {
            **asdict(self),
            "success_rate": self.successes / self.trials,
            "explicit_failure_rate": self.explicit_failures / self.trials,
            "false_accept_rate": self.false_accepts / self.trials,
            "cell_error_rate": self.cell_errors / self.cells,
            "block_error_rate": self.block_errors / self.blocks,
            "erasure_rate": self.erasures / self.blocks,
        }


def _encode(payload: bytes, product_check: bool) -> list[int]:
    if product_check:
        return tanec_core.encode_payload(payload, BLOCK_COLS)
    return tanec_core._encode_data_blocks(payload, BLOCK_COLS, scramble=True)


def _decode(ranks: list[int | None], erasures: set[int], product_check: bool) -> bytes:
    if product_check:
        return tanec_core.decode_payload(ranks, BLOCK_COLS, erasures)
    if erasures:
        raise tanec_core.DecodeError("erasures_remain", "balanced code has no erasure recovery")
    readable = [rank for rank in ranks if rank is not None]
    return tanec_core._read_data_frame(readable, BLOCK_COLS, scramble=True, check_padding=False)


def measure_rank_bias(payloads: int, seed: int) -> dict:
    """Measure pure payload blocks, with no framing, padding, or check blocks.

    Use independent random 120-byte payloads (16 complete ranks each). Cell
    positions are row-major. Average Pearson correlations over the 112
    horizontal and vertical neighboring pairs within a block, counting each
    pair once and omitting pairs with a constant marginal (undefined r).
    """
    if payloads < 1:
        raise ValueError("bias payload count must be positive")
    rng = Random(seed)
    side = tanec_cells.BLOCK_SIDE
    cell_count = tanec_core.CELL_COUNT
    pairs = [(i, i + 1) for i in range(cell_count) if i % side != side - 1]
    pairs += [(i, i + side) for i in range(cell_count - side)]
    black = [0] * cell_count
    joint = [0] * len(pairs)
    blocks = 0
    for _ in range(payloads):
        ranks, _ = tanec_core.pack_bytes(rng.randbytes(120))
        blocks += len(ranks)
        for rank in ranks:
            indices = tanec_core.unrank_block(rank)
            for i in indices:
                black[i] += 1
            observed_black = set(indices)
            for pos, (i, j) in enumerate(pairs):
                joint[pos] += i in observed_black and j in observed_black

    probabilities = [count / blocks for count in black]
    deviations = [probability - 0.5 for probability in probabilities]
    correlations = []
    for (i, j), together in zip(pairs, joint):
        a, b = black[i], black[j]
        if 0 < a < blocks and 0 < b < blocks:
            correlations.append((blocks * together - a * b) / sqrt(a * (blocks - a) * b * (blocks - b)))
    return {
        "seed": seed,
        "payloads": payloads,
        "blocks": blocks,
        "position_black_counts": black,
        "position_black_probabilities": probabilities,
        "min_deviation_from_half": min(deviations),
        "max_deviation_from_half": max(deviations),
        "min_absolute_deviation_from_half": min(map(abs, deviations)),
        "max_absolute_deviation_from_half": max(map(abs, deviations)),
        "adjacent_pairs": len(pairs),
        "pairs_with_defined_correlation": len(correlations),
        "mean_adjacent_pair_correlation": sum(correlations) / len(correlations) if correlations else None,
    }


def run_measurement(
    trials: int = DEFAULT_TRIALS, seed: int = 0, *, max_deviation: int = 2,
    bias_payloads: int = DEFAULT_BIAS_PAYLOADS,
) -> dict:
    """Run all fault levels and return JSON-serializable counts and rates."""
    if trials < 1 or bias_payloads < 1:
        raise ValueError("trial and bias payload counts must be positive")
    if not 0 <= max_deviation < tanec_core.BLACK_COUNT:
        raise ValueError("max_deviation must be in 0..31")

    levels = [(name, fault, level) for name, fault, settings in FAULT_LEVELS for level in settings]
    configurations = []
    for product_check in (False, True):
        size = len(_encode(bytes(PAYLOAD_BYTES), product_check))
        rows = size // BLOCK_COLS
        for mode, order in (
            ("none", list(range(size))), ("splitmix64", interleave.permutation(rows, BLOCK_COLS)),
        ):
            configurations.append((product_check, mode, rows, order, interleave.inverse_permutation(order)))

    counters = [[Counts() for _ in levels] for _ in configurations]
    seeds = Random(seed)
    payload_rng = Random(seeds.getrandbits(64))
    fault_rng = Random(seeds.getrandbits(64))
    bias_seed = seeds.getrandbits(64)
    for _ in range(trials):
        payload = payload_rng.randbytes(PAYLOAD_BYTES)
        fault_seeds = [fault_rng.getrandbits(64) for _ in levels]
        encoded = {product_check: _encode(payload, product_check) for product_check in (False, True)}
        for (product_check, _, _, order, inverse), condition_counts in zip(configurations, counters):
            physical = interleave.permute(encoded[product_check], order)
            cells = tanec_cells.ranks_to_cells(physical, BLOCK_COLS)
            for (_, fault, level), fault_seed, counts in zip(levels, fault_seeds, condition_counts):
                degraded, _ = fault(cells, Random(fault_seed), **level)
                ranked, erasures = tanec_cells.read_blocks(degraded, max_deviation)
                counts.record_observation(cells, degraded, physical, ranked)
                counts.erasures += len(erasures)

                logical = interleave.permute(ranked, inverse)
                logical_erasures = {order[pos] for pos in erasures}
                try:
                    decoded = _decode(logical, logical_erasures, product_check)
                except tanec_core.DecodeError:
                    counts.explicit_failures += 1
                else:
                    if decoded == payload:
                        counts.successes += 1
                    else:
                        counts.false_accepts += 1

    results = []
    for (product_check, mode, rows, _, _), condition_counts in zip(configurations, counters):
        for (name, _, level), counts in zip(levels, condition_counts):
            results.append({
                "code": "balanced+product" if product_check else "balanced",
                "interleave": mode,
                "block_rows": rows,
                "block_cols": BLOCK_COLS,
                "payload_bytes": PAYLOAD_BYTES,
                "payload_bits_per_cell": 8 * PAYLOAD_BYTES / (rows * BLOCK_COLS * tanec_core.CELL_COUNT),
                "fault": name,
                "level": level,
                **counts.report(),
            })
    return {
        "seed": seed,
        "trials_per_condition": trials,
        "max_deviation": max_deviation,
        "results": results,
        "rank_bias": measure_rank_bias(bias_payloads, bias_seed),
    }


def print_summary(report: dict) -> None:
    results = report["results"]
    total_trials = sum(row["trials"] for row in results)
    false_accepts = sum(row["false_accepts"] for row in results)
    if false_accepts:
        print(f"*** FALSE ACCEPTS DETECTED: {false_accepts}/{total_trials} ***", file=sys.stderr)
    print(f"FALSE ACCEPTS (all conditions) {false_accepts}/{total_trials}")
    print("Counts below are numerator/denominator.")
    print(
        "Code / interleave | Grid | Fault level | Success | Explicit fail | "
        "FALSE ACCEPTS | Cell error | Block error | Erasure"
    )
    for row in results:
        level = ", ".join(f"{key}={value}" for key, value in row["level"].items() if key != "orientation")
        trials, cells, blocks = row["trials"], row["cells"], row["blocks"]
        print(
            f"{row['code']} / {row['interleave']} | {row['block_rows']}x{row['block_cols']} | "
            f"{row['fault']} ({level}) | {row['successes']}/{trials} | {row['explicit_failures']}/{trials} | "
            f"{row['false_accepts']}/{trials} | {row['cell_errors']}/{cells} | "
            f"{row['block_errors']}/{blocks} | {row['erasures']}/{blocks}"
        )
    bias = report["rank_bias"]
    correlation = bias["mean_adjacent_pair_correlation"]
    print(
        f"Rank bias over {bias['blocks']} blocks from {bias['payloads']} payloads, "
        f"black probability deviation from 0.5 "
        f"{bias['min_deviation_from_half']:+.4f} to {bias['max_deviation_from_half']:+.4f}"
    )
    mean = f"{correlation:+.4f}" if correlation is not None else "undefined"
    print(f"Mean adjacent-pair r {mean} ({bias['pairs_with_defined_correlation']}/{bias['adjacent_pairs']} pairs)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS, help="trials per condition")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("result.json"))
    parser.add_argument("--max-deviation", type=int, default=2, help="reader black-count tolerance (0..31)")
    parser.add_argument("--bias-payloads", type=int, default=DEFAULT_BIAS_PAYLOADS)
    args = parser.parse_args()
    try:
        report = run_measurement(
            args.trials, args.seed, max_deviation=args.max_deviation, bias_payloads=args.bias_payloads,
        )
    except ValueError as exc:
        parser.error(str(exc))
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_summary(report)


if __name__ == "__main__":
    main()
