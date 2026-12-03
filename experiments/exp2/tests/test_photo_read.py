import cv2
import numpy as np
import pytest

from experiments.exp2 import photo_read as reader
from experiments.exp2 import render_v05, syncband


@pytest.mark.parametrize(("k", "slot_count", "sync_slots"), [
    (4, 41, [5, 10, 15, 20, 25, 30, 35]),
    (8, 37, [9, 18, 27]),
    (16, 35, [17]),
])
def test_layout(k, slot_count, sync_slots):
    rows, slots = reader._layout(k)
    assert rows == 8 * slot_count
    assert slots.tolist() == sync_slots


def test_continuous_path_follows_a_curved_edge():
    path = [2, 2, 3, 4, 4, 3, 2]
    score = np.zeros((len(path), 12))
    score[np.arange(len(path)), path] = 10
    score[3, 10] = 25
    actual = reader._continuous_path(score, [-1, 0, 1], 0.5)
    assert actual.tolist() == path


def test_sync_lattice_rejects_an_extra_deeper_dip():
    targets = np.array([160, 360, 560, 760])
    centers = np.array([156, 359, 564, 771])
    profile = np.full(920, 0.52)
    for center in centers:
        profile[center - 8:center + 9] = 0.19
    profile[382:399] = 0.04
    matched = reader._sync_lattice(profile, targets, pitch=5)
    np.testing.assert_allclose(matched, centers, atol=4)

    profile[750:800] = 0.52
    with pytest.raises(reader.AlignmentError, match="sync_dip_not_found"):
        reader._sync_lattice(profile, targets, pitch=5)


def test_invert_axis_interpolates_fractional_grid_coordinates():
    index = np.array([[0, 1, 2], [0.25, 1.25, 2.25]])
    pixels = np.array([10, 14, 18])
    actual = reader._invert_axis(index, pixels, np.arange(2))
    np.testing.assert_array_equal(actual, [[12, 16], [11, 15]])


def test_vertical_sampling_uses_each_column_and_band_interval():
    rows = 40
    slots = np.array([2])
    paths = np.array([[20, 22], [100, 106], [196, 205]], dtype=float)
    y = reader._interpolate_bands(rows, slots, paths)
    pitch = reader.PITCH
    np.testing.assert_array_equal(y[np.array([4, 20, 36]) * pitch], paths)
    np.testing.assert_array_equal(y[np.array([12, 28]) * pitch], [[60, 64], [148, 155.5]])
    np.testing.assert_array_equal(y[[0, -1]], [[0, 2], [216, 225]])


def test_soft_read_deinterleaves_ranks_and_erases_low_margin_blocks():
    block_rows = 2
    cols = reader.BLOCK_COLS
    logical = list(range(block_rows * cols))
    order = reader.interleave.permutation(block_rows, cols)
    physical = reader.interleave.permute(logical, order)
    truth = np.array(reader.tanec_cells.ranks_to_cells(physical, cols), dtype=bool)
    scores = np.where(truth, 5.0, 250.0)
    # Two adjacent physical blocks straddle the 0.10 contrast rule.
    scores[:8, :8] = np.where(truth[:8, :8], 100.0, 125.0)
    scores[:8, 8:16] = np.where(truth[:8, 8:16], 100.0, 125.5)
    expected = logical.copy()
    expected[order[0]] = None
    ranks, erasures, cells = reader._read_data(scores)
    assert ranks == expected
    assert erasures == {order[0]}
    np.testing.assert_array_equal(cells, truth)


def test_band_numbers_check_the_number_field_and_parity():
    rows, slots = reader._layout(8)
    cells = np.zeros((rows, syncband.COLS), dtype=bool)
    for number, slot in enumerate(slots):
        cells[slot * 8:(slot + 1) * 8] = syncband.sync_band(number)
    assert reader._assess_bands(cells, slots)
    start = slots[1] * 8
    cells[start + 2:start + 6, -23:] = False
    assert not reader._assess_bands(cells, slots)


def test_reader_decodes_with_deliberately_wrong_scoring_grid(tmp_path):
    k = 8
    path = tmp_path / "print.png"
    slots, grid = render_v05.build_grid(k)
    assert render_v05.self_check(slots, grid).count("data") == reader.DATA_ROWS
    render_v05.render(grid, 3, 576, 4, 3, path)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    # Simulate a soft shadow without changing the printed geometry.
    shade = np.linspace(1, 0.50, image.shape[1])
    assert cv2.imwrite(str(path), np.uint8(image * shade))
    np.save(tmp_path / "gt_cells_k8.npy", ~np.array(grid, dtype=bool))

    previous_threads = cv2.getNumThreads()
    cv2.setNumThreads(2)
    try:
        result = reader.read_photo(path, k)
    finally:
        cv2.setNumThreads(previous_threads)
    assert result == {
        "bands_found": 3,
        "band_numbers_ok": True,
        "cell_accuracy": 0.0,
        "erasures": 0,
        "decoded_ok": True,
        "failure_reason": None,
    }


def test_reader_reports_unreadable_image(tmp_path):
    path = tmp_path / "invalid.jpg"
    path.write_bytes(b"not a photo")
    report = reader.read_photo(path, 4)
    assert report["decoded_ok"] is False
    assert report["failure_reason"] == "image_unreadable"
