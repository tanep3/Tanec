use std::{
    collections::{HashMap, HashSet},
    fmt,
};

pub const BLOCK_BITS: usize = 60;
pub const BLOCK_LIMIT: u64 = 1 << BLOCK_BITS;
pub const BLACK_COUNT: usize = 32;
const CELL_COUNT: usize = 64;

const fn binomials() -> [[u64; BLACK_COUNT + 1]; CELL_COUNT + 1] {
    let mut table = [[0; BLACK_COUNT + 1]; CELL_COUNT + 1];
    let mut n = 0;
    while n <= CELL_COUNT {
        table[n][0] = 1;
        let mut k = 1;
        while k <= BLACK_COUNT && k <= n {
            table[n][k] = table[n - 1][k - 1] + table[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    table
}

static COMB: [[u64; BLACK_COUNT + 1]; CELL_COUNT + 1] = binomials();

/// Rank 32 distinct row-major black cell indices in colex order.
pub fn rank_block(cells: &[usize]) -> Result<u64, &'static str> {
    const INVALID_CELLS: &str = "expected 32 distinct black cell indices in 0..63";
    let mut cells: [usize; BLACK_COUNT] = cells.try_into().map_err(|_| INVALID_CELLS)?;
    cells.sort_unstable();
    if cells[BLACK_COUNT - 1] >= CELL_COUNT || cells.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(INVALID_CELLS);
    }
    let rank = cells
        .iter()
        .enumerate()
        .map(|(i, &cell)| COMB[cell][i + 1])
        .sum();
    if rank >= BLOCK_LIMIT {
        return Err("black cell pattern has an unused colex rank");
    }
    Ok(rank)
}

pub fn unrank_block(mut rank: u64) -> Result<[usize; BLACK_COUNT], &'static str> {
    if rank >= BLOCK_LIMIT {
        return Err("rank must be a 60-bit unsigned integer");
    }
    let mut cells = [0; BLACK_COUNT];
    let mut cell = CELL_COUNT;
    for i in (1..=BLACK_COUNT).rev() {
        cell -= 1;
        while COMB[cell][i] > rank {
            cell -= 1;
        }
        cells[i - 1] = cell;
        rank -= COMB[cell][i];
    }
    Ok(cells)
}

/// Pack bytes MSB first and return the blocks and trailing zero-bit count.
pub fn pack_bytes(data: &[u8]) -> (Vec<u64>, usize) {
    let mut blocks = Vec::new();
    let mut pending = 0_u128;
    let mut bits = 0;
    for &byte in data {
        pending = (pending << 8) | u128::from(byte);
        bits += 8;
        if bits >= BLOCK_BITS {
            bits -= BLOCK_BITS;
            blocks.push((pending >> bits) as u64);
            pending &= (1 << bits) - 1;
        }
    }
    if bits == 0 {
        return (blocks, 0);
    }
    let padding = BLOCK_BITS - bits;
    blocks.push((pending << padding) as u64);
    (blocks, padding)
}

pub fn unpack_bytes(blocks: &[u64], padding_bits: usize) -> Result<Vec<u8>, &'static str> {
    if padding_bits >= BLOCK_BITS {
        return Err("padding_bits must be an integer in 0..59");
    }
    let bit_count = (blocks.len() * BLOCK_BITS)
        .checked_sub(padding_bits)
        .filter(|bits| bits % 8 == 0)
        .ok_or("padding must leave a whole number of bytes")?;
    let byte_count = bit_count / 8;
    let mut output = Vec::with_capacity(byte_count);
    let mut pending = 0_u128;
    let mut bits = 0;
    for &block in blocks {
        if block >= BLOCK_LIMIT {
            return Err("block must be a 60-bit unsigned integer");
        }
        pending = (pending << BLOCK_BITS) | u128::from(block);
        bits += BLOCK_BITS;
        while bits >= 8 && output.len() < byte_count {
            bits -= 8;
            output.push((pending >> bits) as u8);
            pending &= (1 << bits) - 1;
        }
    }
    if pending != 0 {
        return Err("nonzero padding bits");
    }
    Ok(output)
}

const fn crc32c_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut remainder = byte as u32;
        let mut bit = 0;
        while bit < 8 {
            remainder = (remainder >> 1) ^ if remainder & 1 != 0 { 0x82F63B78 } else { 0 };
            bit += 1;
        }
        table[byte] = remainder;
        byte += 1;
    }
    table
}

const CRC_TABLE: [u32; 256] = crc32c_table();

pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in data {
        crc = (crc >> 8) ^ CRC_TABLE[(crc as u8 ^ byte) as usize];
    }
    !crc
}

pub fn scramble_blocks(blocks: &[u64]) -> Vec<u64> {
    let mut state = 0x6D2B79F5_u32;
    let mut pending = 0_u128;
    let mut bits = 0;
    blocks
        .iter()
        .map(|&block| {
            while bits < BLOCK_BITS {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                pending = (pending << 32) | u128::from(state);
                bits += 32;
            }
            bits -= BLOCK_BITS;
            let output = block ^ (pending >> bits) as u64;
            pending &= (1 << bits) - 1;
            output
        })
        .collect()
}

fn data_cols(block_cols: usize) -> Result<usize, &'static str> {
    if block_cols < 2 {
        return Err("block_cols must include at least one data column and one check column");
    }
    Ok(block_cols - 1)
}

pub fn add_product_checks(blocks: &[u64], block_cols: usize) -> Result<Vec<u64>, &'static str> {
    let data_cols = data_cols(block_cols)?;
    if blocks.is_empty() || blocks.len() % data_cols != 0 {
        return Err("data blocks must fill one or more complete data rows");
    }
    if blocks.iter().any(|&block| block >= BLOCK_LIMIT) {
        return Err("block must be a 60-bit unsigned integer");
    }
    let mut grid = Vec::new();
    let mut column_checks = vec![0; block_cols];
    for row in blocks.chunks_exact(data_cols) {
        let row_check = row.iter().fold(0, |sum, &block| sum ^ block);
        for (check, block) in column_checks
            .iter_mut()
            .zip(row.iter().copied().chain([row_check]))
        {
            *check ^= block;
        }
        grid.extend_from_slice(row);
        grid.push(row_check);
    }
    grid.extend(column_checks);
    Ok(grid)
}

pub fn encode_payload(data: &[u8], block_cols: usize) -> Result<Vec<u64>, &'static str> {
    let data_cols = data_cols(block_cols)?;
    let length = u32::try_from(data.len()).map_err(|_| "payload length exceeds u32")?;
    let mut frame = length.to_be_bytes().to_vec();
    frame.extend_from_slice(data);
    frame.extend(crc32c(&frame).to_be_bytes());
    let (mut blocks, _) = pack_bytes(&frame);
    blocks.resize(blocks.len().div_ceil(data_cols) * data_cols, 0);
    add_product_checks(&scramble_blocks(&blocks), block_cols)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeError {
    pub reason: &'static str,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.reason)
    }
}

impl std::error::Error for DecodeError {}

const INVALID: DecodeError = DecodeError {
    reason: "invalid_structure",
};

fn line_xor(grid: &[u64], line: &[usize]) -> u64 {
    line.iter().fold(0, |sum, &pos| sum ^ grid[pos])
}

fn peel(
    grid: &mut [u64],
    mut missing: HashSet<usize>,
    lines: &[Vec<usize>],
) -> Result<(), DecodeError> {
    while !missing.is_empty() {
        let previous_count = missing.len();
        for line in lines {
            let mut unknown = line.iter().copied().filter(|pos| missing.contains(pos));
            if let Some(pos) = unknown.next() {
                if unknown.next().is_none() {
                    grid[pos] = line_xor(grid, line);
                    missing.remove(&pos);
                }
            }
        }
        if missing.len() == previous_count {
            return Err(DecodeError {
                reason: "erasures_remain",
            });
        }
    }
    Ok(())
}

/// Outcome of the position-only linear analysis of an erasure
/// pattern: whether the product-code equations determine every
/// erased block uniquely, and — when they do not — which erased
/// positions remain free (one degree of freedom each). A pattern
/// with free positions can still be recovered when per-block
/// alternate candidates pin the free ones (see
/// [`decode_payload_with_alternates`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErasureAnalysis {
    pub unique: bool,
    pub free_positions: Vec<usize>,
}

/// Cap on the free variables the candidate search (stage 3 of
/// [`decode_payload_with_alternates`]) will assign.
pub const MAX_FREE_VARIABLES: usize = 20;
const MAX_DFS_LEAVES: usize = 8192;
const MAX_DFS_CANDIDATES: usize = 512;

/// The product-code equations as a linear system over the erased
/// positions: one equation per grid row and column, requiring the
/// XOR of the whole line to vanish. Each equation holds a
/// coefficient bitset over the erased-variable indices and the XOR
/// of the line's known values — the right-hand side the erased
/// values in that line must reproduce.
struct System {
    vars: Vec<usize>,
    rows: Vec<(Vec<u64>, u64)>,
}

fn build_system(known: &[u64], erasures: &HashSet<usize>, lines: &[Vec<usize>]) -> System {
    let mut vars: Vec<usize> = erasures.iter().copied().collect();
    vars.sort_unstable();
    let index: HashMap<usize, usize> =
        vars.iter().enumerate().map(|(i, &pos)| (pos, i)).collect();
    let words = vars.len().div_ceil(64);
    let rows = lines
        .iter()
        .map(|line| {
            let mut coeffs = vec![0u64; words];
            let mut rhs = 0u64;
            for &pos in line {
                match index.get(&pos) {
                    Some(&var) => coeffs[var / 64] |= 1u64 << (var % 64),
                    None => rhs ^= known[pos],
                }
            }
            (coeffs, rhs)
        })
        .collect();
    System { vars, rows }
}

/// Gauss-Jordan elimination over GF(2). Returns the pivot row of
/// each variable (`None` for free variables) and whether the
/// system is consistent (no all-zero-coefficient row with a
/// nonzero right-hand side).
fn eliminate(system: &mut System) -> (Vec<Option<usize>>, bool) {
    let n = system.vars.len();
    let m = system.rows.len();
    let mut pivot_of: Vec<Option<usize>> = vec![None; n];
    let mut rank = 0usize;
    for col in 0..n {
        let Some(pivot) = (rank..m)
            .find(|&row| (system.rows[row].0[col / 64] >> (col % 64)) & 1 == 1)
        else {
            continue;
        };
        system.rows.swap(rank, pivot);
        let pivot_row = system.rows[rank].clone();
        for row in 0..m {
            if row != rank && (system.rows[row].0[col / 64] >> (col % 64)) & 1 == 1 {
                let (coeffs, rhs) = &mut system.rows[row];
                for (cell, &p) in coeffs.iter_mut().zip(&pivot_row.0) {
                    *cell ^= p;
                }
                *rhs ^= pivot_row.1;
            }
        }
        pivot_of[col] = Some(rank);
        rank += 1;
        if rank == m {
            break;
        }
    }
    let consistent = system
        .rows
        .iter()
        .all(|(coeffs, rhs)| *rhs == 0 || coeffs.iter().any(|&word| word != 0));
    (pivot_of, consistent)
}

/// Analyse an erasure pattern's solvability from positions alone
/// (no block values): the pattern is uniquely solvable iff the
/// erased blocks' row/column incidence has full column rank.
pub fn analyze_erasures(
    erasures: &HashSet<usize>,
    block_rows: usize,
    block_cols: usize,
) -> ErasureAnalysis {
    let rows: Vec<Vec<usize>> = (0..block_rows)
        .map(|row| (0..block_cols).map(|col| row * block_cols + col).collect())
        .collect();
    let cols: Vec<Vec<usize>> = (0..block_cols)
        .map(|col| (0..block_rows).map(|row| row * block_cols + col).collect())
        .collect();
    let lines: Vec<Vec<usize>> = rows.into_iter().chain(cols).collect();
    let zeros = vec![0u64; block_rows * block_cols];
    let mut system = build_system(&zeros, erasures, &lines);
    let (pivot_of, _) = eliminate(&mut system);
    let free_positions: Vec<usize> = system
        .vars
        .iter()
        .zip(&pivot_of)
        .filter(|(_, pivot)| pivot.is_none())
        .map(|(&pos, _)| pos)
        .collect();
    ErasureAnalysis {
        unique: free_positions.is_empty(),
        free_positions,
    }
}

/// A solved linear system: every variable's value expressed as a
/// base value XOR a subset of the free variables' values.
struct LinearSolution {
    vars: Vec<usize>,
    base: Vec<u64>,
    deps: Vec<Vec<usize>>,
    free: Vec<usize>,
}

fn solve_system(
    known: &[u64],
    erasures: &HashSet<usize>,
    lines: &[Vec<usize>],
) -> Option<LinearSolution> {
    let mut system = build_system(known, erasures, lines);
    let (pivot_of, consistent) = eliminate(&mut system);
    if !consistent {
        return None;
    }
    let n = system.vars.len();
    let free: Vec<usize> = (0..n).filter(|&var| pivot_of[var].is_none()).collect();
    let free_index: HashMap<usize, usize> =
        free.iter().enumerate().map(|(i, &var)| (var, i)).collect();
    let mut base = vec![0u64; n];
    let mut deps = vec![Vec::new(); n];
    for var in 0..n {
        if let Some(row) = pivot_of[var] {
            let (coeffs, rhs) = &system.rows[row];
            base[var] = *rhs;
            for &f in &free {
                if (coeffs[f / 64] >> (f % 64)) & 1 == 1 {
                    deps[var].push(free_index[&f]);
                }
            }
        }
    }
    Some(LinearSolution {
        vars: system.vars,
        base,
        deps,
        free,
    })
}

/// Stages 2 and 3 of the extended decode, entered when peeling
/// stalls: Gaussian elimination over the stalled system (stage 2 —
/// a unique solution is applied directly), and, when free
/// variables remain but every one of them has alternate candidates,
/// a small-budget search over assignments of those candidates
/// (stage 3). Returns completed grids to be verified by the
/// caller's syndrome/CRC checks; empty when the system is
/// inconsistent, has too many free variables, or a free variable
/// has no candidate.
fn linear_candidates(
    grid: &[u64],
    erasures: &HashSet<usize>,
    lines: &[Vec<usize>],
    alternates: &HashMap<usize, Vec<u64>>,
) -> Vec<Vec<u64>> {
    let Some(solution) = solve_system(grid, erasures, lines) else {
        return Vec::new();
    };
    let n = solution.vars.len();
    let free_set: HashSet<usize> = solution.free.iter().copied().collect();
    let assemble = |assignment: &[u64]| -> Vec<u64> {
        let mut values = vec![0u64; n];
        for (i, &var) in solution.free.iter().enumerate() {
            values[var] = assignment[i];
        }
        for var in 0..n {
            if free_set.contains(&var) {
                continue;
            }
            let mut value = solution.base[var];
            for &f in &solution.deps[var] {
                value ^= assignment[f];
            }
            values[var] = value;
        }
        let mut out = grid.to_vec();
        for (var, &pos) in solution.vars.iter().enumerate() {
            out[pos] = values[var];
        }
        out
    };
    if solution.free.is_empty() {
        return vec![assemble(&[])];
    }
    if solution.free.len() > MAX_FREE_VARIABLES {
        return Vec::new();
    }
    let mut choices: Vec<Vec<u64>> = Vec::with_capacity(solution.free.len());
    for &var in &solution.free {
        let pos = solution.vars[var];
        let Some(options) = alternates.get(&pos) else {
            return Vec::new();
        };
        let mut deduped: Vec<u64> = Vec::new();
        for &value in options {
            if value < BLOCK_LIMIT && !deduped.contains(&value) {
                deduped.push(value);
            }
        }
        if deduped.is_empty() {
            return Vec::new();
        }
        choices.push(deduped);
    }
    // Mixed-radix enumeration of the candidate combinations, in
    // the caller's plausibility order, bounded in leaves and in
    // collected grids. The caller's syndrome/CRC stage decides.
    let mut candidates = Vec::new();
    let mut digits = vec![0usize; choices.len()];
    let mut leaves = 0usize;
    'enumerate: loop {
        leaves += 1;
        if leaves > MAX_DFS_LEAVES {
            break;
        }
        let assignment: Vec<u64> = digits
            .iter()
            .zip(&choices)
            .map(|(&digit, options)| options[digit])
            .collect();
        candidates.push(assemble(&assignment));
        if candidates.len() >= MAX_DFS_CANDIDATES {
            break;
        }
        let mut at = digits.len();
        loop {
            if at == 0 {
                break 'enumerate;
            }
            at -= 1;
            digits[at] += 1;
            if digits[at] < choices[at].len() {
                break;
            }
            digits[at] = 0;
        }
    }
    candidates
}

fn correct_single_error(grid: &mut [u64], rows: &[Vec<usize>], cols: &[Vec<usize>]) -> bool {
    let syndromes = |lines: &[Vec<usize>]| -> Vec<_> {
        lines
            .iter()
            .map(|line| (line[0], line_xor(grid, line)))
            .filter(|&(_, xor)| xor != 0)
            .collect()
    };
    match (syndromes(rows).as_slice(), syndromes(cols).as_slice()) {
        ([], []) => true,
        ([(row, row_xor)], [(col, col_xor)]) if row_xor == col_xor => {
            grid[row + col] ^= row_xor;
            rows.iter()
                .chain(cols)
                .all(|line| line_xor(grid, line) == 0)
        }
        _ => false,
    }
}

fn read_frame(grid: &[u64], block_cols: usize) -> Result<Vec<u8>, DecodeError> {
    let data_cols = block_cols - 1;
    let blocks: Vec<_> = grid[..grid.len() - block_cols]
        .chunks_exact(block_cols)
        .flat_map(|row| &row[..data_cols])
        .copied()
        .collect();
    let blocks = scramble_blocks(&blocks);
    let padded = unpack_bytes(&blocks, blocks.len() * BLOCK_BITS % 8).map_err(|_| INVALID)?;
    let length = padded.get(..4).ok_or(INVALID)?;
    let payload_size = u32::from_be_bytes(length.try_into().unwrap()) as u64;
    let frame_end = payload_size + 8;
    let row_bits = data_cols as u64 * BLOCK_BITS as u64;
    let expected_rows = (frame_end * 8).div_ceil(row_bits);
    if frame_end > padded.len() as u64 || expected_rows != (blocks.len() / data_cols) as u64 {
        return Err(INVALID);
    }
    let frame_end = frame_end as usize;
    let payload_end = frame_end - 4;
    let expected_crc = u32::from_be_bytes(padded[payload_end..frame_end].try_into().unwrap());
    if crc32c(&padded[..payload_end]) != expected_crc {
        return Err(DecodeError {
            reason: "crc_mismatch",
        });
    }
    if padded[frame_end..].iter().any(|&byte| byte != 0) {
        return Err(INVALID);
    }
    Ok(padded[4..payload_end].to_vec())
}

pub fn decode_payload(
    blocks: &[Option<u64>],
    block_cols: usize,
    erasures: &HashSet<usize>,
) -> Result<Vec<u8>, DecodeError> {
    decode_payload_with_alternates(blocks, block_cols, erasures, &HashMap::new())
}

/// [`decode_payload`], extended with per-block alternate candidates
/// for erased positions. When peeling stalls, the decoder falls
/// back to Gaussian elimination over the remaining system; if
/// free variables remain and every one of them has at least one
/// alternate candidate, a bounded search assigns candidates to
/// the free positions. Every completed grid still has to pass the
/// syndrome checks and the frame CRC, and two distinct passing
/// payloads are reported as ambiguous — alternates can only ever
/// propose, never validate.
pub fn decode_payload_with_alternates(
    blocks: &[Option<u64>],
    block_cols: usize,
    erasures: &HashSet<usize>,
    alternates: &HashMap<usize, Vec<u64>>,
) -> Result<Vec<u8>, DecodeError> {
    if block_cols < 2
        || blocks.len() / block_cols < 2
        || blocks.len() % block_cols != 0
        || erasures.iter().any(|&pos| pos >= blocks.len())
    {
        return Err(INVALID);
    }
    let grid: Vec<_> = blocks
        .iter()
        .enumerate()
        .map(|(pos, &block)| {
            if erasures.contains(&pos) {
                Ok(0)
            } else {
                block.filter(|&value| value < BLOCK_LIMIT).ok_or(INVALID)
            }
        })
        .collect::<Result<_, _>>()?;
    let rows: Vec<Vec<_>> = (0..grid.len())
        .step_by(block_cols)
        .map(|start| (start..start + block_cols).collect())
        .collect();
    let cols: Vec<Vec<_>> = (0..block_cols)
        .map(|col| (col..grid.len()).step_by(block_cols).collect())
        .collect();

    let candidates = if erasures.len() == 1 {
        let pos = *erasures.iter().next().unwrap();
        [&rows[pos / block_cols], &cols[pos % block_cols]]
            .into_iter()
            .map(|line| {
                let mut candidate = grid.clone();
                candidate[pos] = line_xor(&candidate, line);
                candidate
            })
            .collect()
    } else {
        let lines: Vec<_> = rows.iter().chain(&cols).cloned().collect();
        let mut peeled = grid.clone();
        match peel(&mut peeled, erasures.clone(), &lines) {
            Ok(()) => vec![peeled],
            Err(error) => {
                let found = linear_candidates(&grid, erasures, &lines, alternates);
                if found.is_empty() {
                    return Err(error);
                }
                found
            }
        }
    };

    let mut passing = None;
    let mut frame_error = None;
    for mut candidate in candidates {
        if !correct_single_error(&mut candidate, &rows, &cols) {
            continue;
        }
        match read_frame(&candidate, block_cols) {
            Ok(payload) => {
                if let Some((ref previous, _)) = passing {
                    if *previous != candidate {
                        return Err(DecodeError {
                            reason: "ambiguous",
                        });
                    }
                }
                passing = Some((candidate, payload));
            }
            Err(error) if frame_error.is_none() || error.reason == "crc_mismatch" => {
                frame_error = Some(error);
            }
            Err(_) => {}
        }
    }
    passing.map(|(_, payload)| payload).ok_or_else(|| {
        frame_error.unwrap_or(DecodeError {
            reason: "syndrome_mismatch",
        })
    })
}
