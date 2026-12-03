"""Read and validate a photographed Tanec v0.5 grid."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

if __package__:
    from ..exp1 import interleave, tanec_cells, tanec_core
    from . import syncband
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp1"))
    import interleave
    import syncband
    import tanec_cells
    import tanec_core


SIDE = tanec_cells.BLOCK_SIDE
COLS = syncband.COLS
BLOCK_COLS = COLS // SIDE
DATA_ROWS = 32
MIN_MARGIN = 0.10
# The 3-dot print has a 4-dot quiet zone between the frame and the cells.
FRAME_INSET = 4 / 3 + 0.5
PITCH = 5
PAD = 100


class AlignmentError(ValueError):
    pass


def _layout(k):
    if k not in (4, 8, 16):
        raise ValueError("K must be 4, 8 or 16")
    end = DATA_ROWS + DATA_ROWS // k
    slots = np.arange(k + 1, end, k + 1)
    return (end + 1) * SIDE, slots


def _sample(image, x, y):
    x, y = np.broadcast_arrays(x, y)
    return cv2.remap(image, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _deskew(gray, rows):
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 10)
    density = cv2.boxFilter(ink.astype(np.float32) / 255, -1, (24, 24))
    mask = cv2.morphologyEx(np.uint8(density > 0.18), cv2.MORPH_CLOSE,
                            np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise AlignmentError("ink_blob_not_found")
    blob = max(contours, key=cv2.contourArea)
    if cv2.contourArea(blob) < 0.04 * gray.size:
        raise AlignmentError("ink_blob_too_small")
    corners = cv2.approxPolyDP(blob, 0.009 * cv2.arcLength(blob, True), True)
    if len(corners) != 4:
        corners = cv2.boxPoints(cv2.minAreaRect(blob))
    corners = corners.reshape(4, 2)
    sums, diffs = corners.sum(axis=1), np.diff(corners, axis=1).ravel()
    corners = corners[[sums.argmin(), diffs.argmin(), sums.argmax(), diffs.argmax()]]
    if not cv2.isContourConvex(corners.astype(np.float32)):
        raise AlignmentError("invalid_ink_blob_corners")
    width = round((COLS + 2 * FRAME_INSET) * PITCH)
    height = round((rows + 2 * FRAME_INSET) * PITCH)
    target = np.float32([[PAD, PAD], [PAD + width, PAD],
                         [PAD + width, PAD + height], [PAD, PAD + height]])
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    size = (width + 2 * PAD, height + 2 * PAD)
    ink = cv2.warpPerspective(ink, transform, size)
    center = (size[0] / 2, size[1] / 2)

    def sharpness(angle):
        matrix = cv2.getRotationMatrix2D(center, angle, 1)
        rotated = cv2.warpAffine(ink, matrix, size)
        left, right = PAD + width // 4, PAD + 3 * width // 4
        profile = (rotated[PAD:PAD + height, left:right] > 120).mean(axis=1)
        return np.square(np.diff(profile, n=3)).mean()

    angle = max(np.arange(-1.2, 1.21, 0.15), key=sharpness)
    rotate = np.vstack([cv2.getRotationMatrix2D(center, angle, 1), [0, 0, 1]])
    photo = cv2.warpPerspective(gray, rotate @ transform, size)
    return _normalize(photo), width, height


def _normalize(gray):
    # Estimate the local white and black levels from several cells. The
    # minimum range prevents amplifying noise in the unprinted paper.
    kernel = np.ones((9, 9), np.uint8)
    low = cv2.GaussianBlur(cv2.erode(gray, kernel).astype(np.float32), (0, 0), 9)
    high = cv2.GaussianBlur(cv2.dilate(gray, kernel).astype(np.float32), (0, 0), 9)
    low = np.minimum(low, high - 18)
    return np.clip(255 * (gray - low) / (high - low), 0, 255)


def _continuous_path(score, steps, penalty):
    """Find a top-to-bottom path, penalizing changes in transverse position."""
    cumulative = score[0].copy()
    back = np.empty(score.shape, dtype=np.int16)
    cols = np.arange(score.shape[1])
    steps = np.asarray(steps)
    source = cols[None, :] + steps[:, None]
    valid = (source >= 0) & (source < len(cols))
    source = source.clip(0, len(cols) - 1)
    for row in range(1, len(score)):
        moves = np.where(valid, cumulative[source] - penalty * steps[:, None]**2, -np.inf)
        best = moves.argmax(axis=0)
        back[row] = source[best, cols]
        cumulative = score[row] + moves[best, cols]
    path = np.empty(len(score), dtype=int)
    path[-1] = cumulative.argmax()
    for row in range(len(score) - 1, 0, -1):
        path[row - 1] = back[row, path[row]]
    return path


def _track_edge(gray, along, across):
    search = np.arange(across - 70, across + 71)
    positions = np.arange(PAD - 12, along + 13, 3)
    blur = cv2.boxFilter(gray, -1, (3, 15))
    center = blur[np.ix_(positions, search)]
    left = blur[np.ix_(positions, search - 5)]
    right = blur[np.ix_(positions, search + 5)]
    score = np.minimum(left, right) - center - 0.16 * abs(search - across)
    path = search[_continuous_path(score, np.arange(-2, 3), 4)]
    smooth = cv2.GaussianBlur(path[:, None].astype(np.float32), (1, 0), 0, sigmaY=3)
    return positions, smooth[:, 0]


def _frame_grid(photo, width, height):
    left = _track_edge(photo, PAD + height, PAD)
    right = _track_edge(photo, PAD + height, PAD + width)
    top = _track_edge(photo.T, PAD + width, PAD)
    bottom = _track_edge(photo.T, PAD + width, PAD + height)
    corners = []
    for vertical, horizontal, x, y in (
        (left, top, PAD, PAD), (right, top, PAD + width, PAD),
        (left, bottom, PAD, PAD + height), (right, bottom, PAD + width, PAD + height),
    ):
        for _ in range(4):
            x = np.interp(y, *vertical)
            y = np.interp(x, *horizontal)
        corners.append((x, y))
    tl, tr, bl, br = np.asarray(corners)
    # Blend the vertical paths for x and the horizontal paths for y.
    u = np.linspace(0, 1, width + 1)[None, :]
    v = np.linspace(0, 1, height + 1)[:, None]
    tx, bx = tl[0] + u * (tr[0] - tl[0]), bl[0] + u * (br[0] - bl[0])
    ly, ry = tl[1] + v * (bl[1] - tl[1]), tr[1] + v * (br[1] - tr[1])
    x = (1 - u) * np.interp(ly, *left) + u * np.interp(ry, *right)
    y = (1 - v) * np.interp(tx, *top) + v * np.interp(bx, *bottom)
    return _sample(photo, x, y)


def _sync_lattice(profile, targets, pitch, hints=None):
    """Match dips to nominal slots with a penalty for changes in spacing."""
    if not len(targets):
        return np.empty(0)
    smooth = np.convolve(profile, np.ones(round(2 * pitch)) / round(2 * pitch), "same")
    window = round(7 * pitch)
    width = round(1.5 * pitch)
    candidates = []
    strengths = []
    if hints is None:
        hints = targets
    for hint in hints:
        lo, hi = round(hint) - window, round(hint) + window + 1
        y = np.arange(lo, hi)
        before, after = smooth[y - 4 * width], smooth[y + 4 * width]
        # Another nearby dip can contaminate one shoulder of a real stripe.
        background = 0.75 * np.maximum(before, after) + 0.25 * np.minimum(before, after)
        segment = smooth[y]
        evidence = background - segment
        minima = (segment[1:-1] <= segment[:-2]) & (segment[1:-1] <= segment[2:])
        keep = minima & (evidence[1:-1] > 0.12) & (segment[1:-1] < 0.41)
        if not keep.any():
            raise AlignmentError("sync_dip_not_found")
        candidates.append(y[1:-1][keep])
        strengths.append(evidence[1:-1][keep])
    # Retain a best path for each pair of consecutive candidates. Compare
    # neighbouring gaps as well as their deviation from the nominal period.
    scores = strengths[0]
    paths = [(y,) for y in candidates[0]]
    for index in range(1, len(targets)):
        best_paths = {}
        gap = targets[index] - targets[index - 1]
        for path, score in zip(paths, scores):
            for y, strength in zip(candidates[index], strengths[index]):
                spacing = y - path[-1]
                change = 0 if index < 2 else spacing - (path[-1] - path[-2])
                if abs(spacing - gap) > 5 * pitch or abs(change) > 4 * pitch:
                    continue
                value = score + strength - 0.008 * ((spacing - gap) / pitch)**2
                value -= 0.025 * (change / pitch)**2
                pair = (path[-1], y)
                if pair not in best_paths or value > best_paths[pair][0]:
                    best_paths[pair] = (value, path + (y,))
        if not best_paths:
            raise AlignmentError("invalid_sync_lattice")
        scores, paths = zip(*best_paths.values())
    return np.array(paths[np.argmax(scores)], dtype=float)


def _edge_phase(image, perpendicular_sigma, region=slice(None)):
    """Measure displacement modulo one cell using the periodic edge energy."""
    x = np.arange(image.shape[1])
    omega = 2 * np.pi / PITCH
    energy = abs(cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=1))
    real = cv2.GaussianBlur((energy * np.cos(omega * x)).astype(np.float32),
                            (0, 0), 8, sigmaY=perpendicular_sigma)
    imag = cv2.GaussianBlur((energy * np.sin(omega * x)).astype(np.float32),
                            (0, 0), 8, sigmaY=perpendicular_sigma)
    return np.unwrap(np.arctan2(imag[:, region], real[:, region]), axis=1) / omega


def _invert_axis(index, pixels, cells):
    """Interpolate cell centers in a measured lattice, one profile at a time."""
    index = np.maximum.accumulate(index, axis=1)
    return np.stack([np.interp(cells + 0.5, row, pixels) for row in index]).astype(np.float32)


def _column_centers(frame):
    # Estimate phase clear of the frame and quiet zone. The frame inset
    # resolves the whole-cell ambiguity along the left. Allow for blur and
    # the displacement of the measured frame center relative to the print.
    inset = (FRAME_INSET + 0.36) * PITCH
    start = round(inset + 4 * PITCH)
    stop = frame.shape[1] - start
    pixels = np.arange(start, stop)
    phase = _edge_phase(frame, perpendicular_sigma=36, region=slice(start, stop))
    phase -= PITCH * np.rint((phase[:, :1] - inset) / PITCH)
    centers = _invert_axis((pixels - phase) / PITCH, pixels, np.arange(COLS))
    # Extend the nearest interior phase through the narrow edge strips.
    centers[:, :4] = centers[:, [4]] + (np.arange(4) - 4) * PITCH
    centers[:, -4:] = centers[:, [-5]] + np.arange(1, 5) * PITCH
    return centers


def _band_paths(strip, dips):
    """Find START, numbered SYNC and END centers across the strip."""
    patterns = [syncband.start_band(), *(syncband.sync_band(n) for n in range(len(dips))),
                syncband.end_band()]
    inset = FRAME_INSET * PITCH
    targets = [inset + 4 * PITCH, *dips, len(strip) - 1 - inset - 4 * PITCH]
    x = np.arange(COLS)[None, :]
    paths = []
    for pattern, target in zip(patterns, targets):
        template = 1 - 2 * np.array(pattern, dtype=np.float32)
        positions = np.arange(round(target) - 24, round(target) + 25)
        score = np.zeros((len(positions), COLS), dtype=np.float32)
        for row, expected in enumerate(template):
            sample = _sample(strip, x, positions[:, None] + (row - 3.5) * PITCH)
            score += expected * (sample - 127.5)
        score = cv2.GaussianBlur(score, (0, 0), 5, sigmaY=1)
        selected = _continuous_path(score.T, np.arange(-2, 3), 10)
        path = positions[selected].astype(np.float32)
        paths.append(cv2.GaussianBlur(path[None, :], (0, 0), 3)[0])
    return np.asarray(paths)


def _interpolate_bands(rows, slots, paths):
    """Map fractional cell rows to photo rows between adjacent band centers."""
    anchors = np.r_[4, slots * SIDE + 4, rows - 4]
    cells = np.arange(rows * PITCH + 1) / PITCH
    y = np.stack([np.interp(cells, anchors, path) for path in paths.T], axis=1)
    y[:4 * PITCH] = paths[0] + (cells[:4 * PITCH, None] - 4) * PITCH
    y[-4 * PITCH:] = paths[-1] + (cells[-4 * PITCH:, None] - rows + 4) * PITCH
    return y.astype(np.float32)


def _row_centers(strip, y, slots):
    """Refine the row positions using cell edges within each band interval."""
    columns = np.arange(COLS)[None, :]
    rectified = _sample(strip, columns, y)
    # Match the horizontal and vertical scales for the edge-energy filter.
    expanded = cv2.resize(rectified, (COLS * PITCH, len(rectified)))
    phase = _edge_phase(expanded.T, perpendicular_sigma=45)[PITCH // 2::PITCH]
    rows = (len(rectified) - 1) // PITCH
    anchors = np.r_[4, slots * SIDE + 4, rows - 4]
    centers = np.empty((COLS, rows), dtype=np.float32)
    for j, (lo, hi) in enumerate(zip(anchors, anchors[1:])):
        first = 0 if j == 0 else lo
        stop = rows if j == len(anchors) - 2 else hi
        pixels = np.arange(first * PITCH, stop * PITCH + 1)
        # Read the phase near both anchors, in the data beside the timing band.
        shoulders = np.r_[(lo + 3) * PITCH:(lo + 6) * PITCH,
                          (hi - 6) * PITCH:(hi - 3) * PITCH]
        reference = np.median(phase[:, shoulders], axis=1)
        shift = PITCH * np.rint(reference / PITCH)
        index = (pixels - phase[:, pixels] + shift[:, None]) / PITCH
        centers[:, first:stop] = _invert_axis(index, pixels, np.arange(first, stop))
    return _sample(y, columns, centers.T)


def _sample_grid(frame, rows, slots, dip_hints=None):
    x = _column_centers(frame)
    columns = np.arange(COLS)[None, :]
    strip = _sample(frame, x, np.arange(len(frame))[:, None])
    # Number-field segments 4 through 6 are white for all v0.5 band numbers.
    profile = (strip[:, COLS // 2:COLS * 7 // 8] < 120).mean(axis=1)
    dips = _sync_lattice(profile, (slots * SIDE + 4 + FRAME_INSET) * PITCH, PITCH, dip_hints)
    paths = _band_paths(strip, dips)
    if np.any(np.diff(paths, axis=0) < 8 * PITCH):
        raise AlignmentError("invalid_band_paths")
    y = _interpolate_bands(rows, slots, paths)
    source_y = _row_centers(strip, y, slots)
    source_x = _sample(x, columns, source_y)
    # Restore some of the edge contrast lost to camera blur and remapping.
    # The filter radius is small relative to the five-pixel cell pitch.
    blurred = cv2.GaussianBlur(frame, (0, 0), 1.1)
    sharpened = np.clip(frame + 0.7 * (frame - blurred), 0, 255)
    scores = _sample(sharpened, source_x, source_y)
    # The seven repeated timing rows give very little vertical edge energy.
    # Use their direct template fit to sample START and END.
    anchored_y = y[PITCH // 2::PITCH]
    anchored = _sample(frame, _sample(x, columns, anchored_y), anchored_y)
    scores[:SIDE] = anchored[:SIDE]
    scores[-SIDE:] = anchored[-SIDE:]
    return scores


def _read_data(scores):
    """Rank the 32 darkest cells in each block and de-interleave the result."""
    block_rows = scores.shape[0] // SIDE
    blocks = scores.reshape(block_rows, SIDE, BLOCK_COLS, SIDE).transpose(0, 2, 1, 3)
    blocks = blocks.reshape(-1, SIDE * SIDE)
    order = np.argsort(blocks, axis=1, kind="stable")
    count = tanec_core.BLACK_COUNT
    cutoffs = np.take_along_axis(blocks, order[:, count - 1:count + 1], axis=1)
    margins = (cutoffs[:, 1] - cutoffs[:, 0]) / 255
    patterns = np.zeros_like(blocks, dtype=bool)
    np.put_along_axis(patterns, order[:, :count], True, axis=1)
    ranks = []
    for margin, pattern in zip(margins, patterns.reshape(-1, SIDE, SIDE)):
        rank = None
        if margin >= MIN_MARGIN:
            try:
                rank = tanec_cells.pattern_to_rank(pattern.tolist())
            except ValueError:
                pass  # Some 32-black-cell patterns are outside the codec alphabet.
        ranks.append(rank)
    physical_order = interleave.permutation(block_rows, BLOCK_COLS)
    erasures = {index for index, rank in zip(physical_order, ranks) if rank is None}
    logical = interleave.permute(ranks, interleave.inverse_permutation(physical_order))
    cells = patterns.reshape(block_rows, BLOCK_COLS, SIDE, SIDE).transpose(0, 2, 1, 3)
    return logical, erasures, cells.reshape(-1, COLS)


def _assess_bands(cells, slots):
    numbers = [syncband.read_number_field(cells[s * SIDE + 2:s * SIDE + 6].tolist())
               for s in slots]
    return numbers == list(range(len(slots)))


def _score_cells(cells, photo_path, k):
    filename = f"gt_cells_k{k}.npy"
    for folder in (photo_path.parent, photo_path.parent.parent, Path(__file__).with_name("photo")):
        reference = folder / filename
        if reference.is_file():
            truth = np.load(reference, allow_pickle=False)
            if truth.shape == cells.shape:
                return float(np.mean(cells == truth))
    return None


def read_photo(path, k):
    """Return the CLI report for a v0.5 photograph."""
    rows, slots = _layout(k)
    result = dict(bands_found=0, band_numbers_ok=False, cell_accuracy=None,
                  erasures=None, decoded_ok=False, failure_reason=None)
    path = Path(path)
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        result["failure_reason"] = "image_unreadable"
        return result
    try:
        photo, width, height = _deskew(gray, rows)
        targets = PAD + (slots * SIDE + 4 + FRAME_INSET) * PITCH
        left, right = PAD + width // 2, PAD + width * 7 // 8
        profile = (photo[:, left:right] < 120).mean(axis=1)
        try:
            dips = _sync_lattice(profile, targets, PITCH)
        except AlignmentError:
            # Curvature can wash out a dip until the frame has been flattened.
            hints = None
        else:
            result["bands_found"] = len(dips)
            hints = dips - PAD
        frame = _frame_grid(photo, width, height)
        scores = _sample_grid(frame, rows, slots, hints)
        result["bands_found"] = len(slots)
    except AlignmentError as exc:
        result["failure_reason"] = str(exc)
        return result

    cells = scores < 127.5
    result["band_numbers_ok"] = _assess_bands(cells, slots)
    band_slots = np.r_[0, slots, rows // SIDE - 1]
    data = np.repeat(~np.isin(np.arange(rows // SIDE), band_slots), SIDE)
    ranks, erasures, cells[data] = _read_data(scores[data])
    result["erasures"] = len(erasures)
    try:
        decoded = tanec_core.decode_payload(ranks, BLOCK_COLS, erasures)
    except tanec_core.DecodeError as exc:
        result["failure_reason"] = exc.reason
    else:
        # The fixture payload is used only to assess the already decoded bytes.
        if __package__:
            from .render_v05 import PAYLOAD
        else:
            from render_v05 import PAYLOAD
        result["decoded_ok"] = decoded == PAYLOAD
        if not result["decoded_ok"]:
            result["failure_reason"] = "unexpected_payload"
    result["cell_accuracy"] = _score_cells(cells, path, k)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("K", type=int, choices=(4, 8, 16))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    print(json.dumps(read_photo(args.photo, args.K)))


if __name__ == "__main__":
    main()
