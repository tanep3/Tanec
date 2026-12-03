use std::sync::LazyLock;

use crate::interleave::splitmix64;

pub const COLS: usize = 184;
const SEGMENT_WIDTH: usize = 23;
pub type TimingRow = [bool; COLS];
pub type Band = [TimingRow; 8];

struct TimingPattern {
    row: TimingRow,
    seed: u64,
    max_sidelobe: i32,
}

static TIMING: LazyLock<TimingPattern> = LazyLock::new(|| {
    for seed in 1_u64..10_000 {
        let mut state = seed.wrapping_mul(0x2545F4914F6CDD1D);
        let mut row = [false; COLS];
        for chunk in row.chunks_mut(64) {
            let word = splitmix64(&mut state);
            for (i, cell) in chunk.iter_mut().enumerate() {
                *cell = word >> i & 1 != 0;
            }
        }
        if row.iter().eq(row.iter().rev()) {
            continue;
        }
        let max_sidelobe = (1..COLS)
            .map(|shift| {
                (0..COLS)
                    .map(|i| {
                        if row[i] == row[(i + shift) % COLS] {
                            1_i32
                        } else {
                            -1
                        }
                    })
                    .sum::<i32>()
                    .abs()
            })
            .max()
            .unwrap();
        if max_sidelobe <= 62 {
            return TimingPattern {
                row,
                seed,
                max_sidelobe,
            };
        }
    }
    panic!("no timing pattern found")
});

pub fn timing_row() -> TimingRow {
    TIMING.row
}

/// Return the searched seed and maximum absolute cyclic sidelobe.
pub fn timing_pattern_parameters() -> (u64, i32) {
    (TIMING.seed, TIMING.max_sidelobe)
}

pub fn number_field_rows(index: usize) -> [TimingRow; 4] {
    assert!(index < 64, "sync index out of range");
    let segments = 1 | (index << 1) | (((index.count_ones() % 2) as usize) << 7);
    let row = std::array::from_fn(|col| segments >> (col / SEGMENT_WIDTH) & 1 != 0);
    [row; 4]
}

pub fn sync_band(index: usize) -> Band {
    let mut band = [timing_row(); 8];
    band[2..6].copy_from_slice(&number_field_rows(index));
    band
}

pub fn start_band() -> Band {
    let mut band = [timing_row(); 8];
    band[0] = [true; COLS];
    band
}

pub fn end_band() -> Band {
    let mut band = [timing_row(); 8];
    band[7] = [true; COLS];
    band
}

pub fn read_number_field(rows: &[TimingRow; 4]) -> Option<usize> {
    let segments: [bool; 8] = std::array::from_fn(|segment| {
        let start = segment * SEGMENT_WIDTH;
        (start..start + SEGMENT_WIDTH)
            .filter(|&col| rows.iter().filter(|row| row[col]).count() >= 2)
            .count()
            >= 12
    });
    let index = segments[1..7]
        .iter()
        .enumerate()
        .fold(0_usize, |value, (bit, &black)| {
            value | (usize::from(black) << bit)
        });
    (segments[0] && (index.count_ones() % 2 != 0) == segments[7]).then_some(index)
}
