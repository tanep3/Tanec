import io
import json
from contextlib import redirect_stderr, redirect_stdout
from random import Random
from unittest import TestCase
from unittest.mock import patch

from .. import faults, interleave, measure, tanec_cells
from ..tanec_core import BLOCK_LIMIT, DecodeError


class CellReaderTests(TestCase):
    def test_rank_and_grid_round_trips(self):
        for rank in (0, 1, BLOCK_LIMIT - 1):
            self.assertEqual(tanec_cells.pattern_to_rank(tanec_cells.rank_to_pattern(rank)), rank)
        ranks = [1, 4, 9, 16, 25, BLOCK_LIMIT - 1]
        cells = tanec_cells.ranks_to_cells(ranks, 3)
        self.assertEqual(tanec_cells.block_shape(cells), (2, 3))
        self.assertEqual(tanec_cells.read_blocks(cells, 0), (ranks, set()))

    def test_reader_snaps_by_index_and_erases_on_excess_deviation(self):
        too_few = tanec_cells.rank_to_pattern(0)
        too_few[0][0] = False
        too_many = tanec_cells.rank_to_pattern(0)
        too_many[4][0] = True
        for observed in (too_few, too_many):
            self.assertEqual(tanec_cells.read_blocks(observed, 1), ([0], set()))
            self.assertEqual(tanec_cells.read_blocks(observed, 0), ([None], {0}))

    def test_unused_colex_rank_is_erased_even_at_weight_32(self):
        observed = [[row >= 4] * 8 for row in range(8)]
        self.assertEqual(sum(map(sum, observed)), 32)
        self.assertEqual(tanec_cells.read_blocks(observed), ([None], {0}))


class FaultTests(TestCase):
    def test_each_fault_level_is_seeded_and_reports_hit_blocks(self):
        cells = tanec_cells.ranks_to_cells(list(range(18)), 6)
        original = [row.copy() for row in cells]
        for name, fault, levels in measure.FAULT_LEVELS:
            for level in levels:
                with self.subTest(fault=name, level=level):
                    degraded, hits = fault(cells, Random(4), **level)
                    self.assertEqual((degraded, hits), fault(cells, Random(4), **level))
                    self.assertEqual(cells, original)
                    self.assertEqual(tanec_cells.block_shape(degraded), (3, 6))
                    self.assertTrue(hits <= set(range(18)))
                    changed = {
                        (row // 8) * 6 + col // 8
                        for row in range(24)
                        for col in range(48)
                        if cells[row][col] != degraded[row][col]
                    }
                    self.assertTrue(changed <= hits)

    def test_flip_and_stain_probability_endpoints(self):
        cells = tanec_cells.rank_to_pattern(0)
        self.assertEqual(faults.random_flips(cells, Random(2), p=0), (cells, set()))
        inverted = [[not value for value in row] for row in cells]
        self.assertEqual(faults.random_flips(cells, Random(2), p=1), (inverted, {0}))
        self.assertEqual(
            faults.rectangular_stain(cells, Random(2), height=8, width=8, q=0), (cells, set()),
        )
        self.assertEqual(
            faults.rectangular_stain(cells, Random(2), height=8, width=8, q=1), ([[True] * 8] * 8, {0}),
        )

    def test_swaps_preserve_weight_and_dropout_erases_its_entire_region(self):
        cells = tanec_cells.ranks_to_cells(list(range(6)), 3)
        swapped, hits = faults.same_count_swaps(cells, Random(5), blocks=3, pairs_per_block=2)
        self.assertEqual(len(hits), 3)
        for pos in range(6):
            row, col = divmod(pos, 3)
            top, left = row * 8, col * 8
            self.assertEqual(sum(sum(line[left:left + 8]) for line in swapped[top:top + 8]), 32)
        self.assertEqual(sum(a != b for row, other in zip(cells, swapped) for a, b in zip(row, other)), 12)
        blanked, hits = faults.block_dropout(cells, Random(5), height=2, width=2)
        received, erased = tanec_cells.read_blocks(blanked, max_deviation=31)
        self.assertEqual(len(erased), 4)
        self.assertEqual(erased, hits)
        self.assertEqual(received, [None if pos in hits else pos for pos in range(6)])


class MeasurementTests(TestCase):
    def test_interleave_round_trips_and_remaps_erasures(self):
        order = interleave.permutation(3, 6)
        self.assertEqual(order, interleave.permutation(3, 6))
        self.assertNotEqual(order, interleave.permutation(6, 3))
        self.assertEqual(sorted(order), list(range(18)))
        values = [*range(17), None]
        physical = interleave.permute(values, order)
        self.assertEqual(interleave.permute(physical, interleave.inverse_permutation(order)), values)
        self.assertEqual(order[physical.index(None)], 17)

    def test_measurement_has_every_condition_and_counter(self):
        report = measure.run_measurement(3, 21, bias_payloads=4)
        self.assertEqual(report, json.loads(json.dumps(report)))
        self.assertEqual(report, measure.run_measurement(3, 21, bias_payloads=4))
        results = report["results"]
        levels = sum(len(levels) for _, _, levels in measure.FAULT_LEVELS)
        self.assertEqual(len(results), 4 * levels)
        for row in results:
            self.assertEqual(row["trials"], 3)
            self.assertEqual(row["successes"] + row["explicit_failures"] + row["false_accepts"], 3)
            self.assertEqual(row["blocks"], 3 * row["block_rows"] * row["block_cols"])
            self.assertEqual(row["cells"], row["blocks"] * 64)
            self.assertLessEqual(row["block_errors"] + row["erasures"], row["blocks"])
            self.assertEqual(row["cell_error_rate"], row["cell_errors"] / row["cells"])
            self.assertEqual(row["block_error_rate"], row["block_errors"] / row["blocks"])
            self.assertEqual(row["erasure_rate"], row["erasures"] / row["blocks"])
            self.assertEqual(row["false_accept_rate"], row["false_accepts"] / row["trials"])
            if row["fault"] == "block_dropout" and row["level"] == {"height": 1, "width": 1}:
                self.assertEqual(row["cell_errors"], 3 * 32)
                self.assertEqual(row["erasures"], 3)
                self.assertEqual(row["successes"], 3 if row["code"] == "balanced+product" else 0)
            if row["fault"] == "block_dropout" and row["level"] == {"height": 2, "width": 2}:
                self.assertEqual(row["erasures"], 3 * 4)
                interleaved_product = row["code"] == "balanced+product" and row["interleave"] == "splitmix64"
                self.assertEqual(row["successes"], 3 if interleaved_product else 0)

    def test_balanced_control_uses_frame_crc(self):
        payload = b"sample"
        ranks = measure._encode(payload, product_check=False)
        ranks[-1] ^= 1  # A padding error leaves the frame and CRC intact.
        self.assertEqual(measure._decode(ranks, set(), False), payload)
        ranks[0] ^= 1  # A payload bit error changes the CRC.
        with self.assertRaises(DecodeError) as failure:
            measure._decode(ranks, set(), False)
        self.assertEqual(failure.exception.reason, "crc_mismatch")

    def test_wrong_returned_bytes_are_counted_and_printed_as_false_accepts(self):
        with patch.object(measure, "_decode", return_value=b"wrong"):
            report = measure.run_measurement(1, 0, bias_payloads=1)
        for row in report["results"]:
            self.assertEqual((row["successes"], row["explicit_failures"], row["false_accepts"]), (0, 0, 1))
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            measure.print_summary(report)
        total = len(report["results"])
        self.assertIn(f"FALSE ACCEPTS (all conditions) {total}/{total}", output.getvalue())
        self.assertIn(f"FALSE ACCEPTS DETECTED: {total}/{total}", errors.getvalue())

    def test_rank_bias_smoke(self):
        bias = measure.measure_rank_bias(16, 113)
        probabilities = bias["position_black_probabilities"]
        self.assertEqual(len(probabilities), 64)
        self.assertEqual(bias["blocks"], 256)
        self.assertEqual(sum(probabilities), 32)
        self.assertTrue(all(0.05 < p < 0.95 for p in probabilities))
        self.assertEqual(bias["min_deviation_from_half"], min(probabilities) - 0.5)
        self.assertEqual(bias["max_deviation_from_half"], max(probabilities) - 0.5)
        self.assertEqual(bias["pairs_with_defined_correlation"], 112)
        self.assertLess(abs(bias["mean_adjacent_pair_correlation"]), 0.15)
