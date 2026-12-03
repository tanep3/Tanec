use crate::codec::{rank_block, unrank_block};

pub const SIDE: usize = 8;

pub fn ranks_to_cells(ranks: &[u64], block_cols: usize) -> Result<Vec<Vec<bool>>, &'static str> {
    if block_cols == 0 || ranks.is_empty() || ranks.len() % block_cols != 0 {
        return Err("ranks must fill one or more complete block rows");
    }
    let mut cells = vec![vec![false; block_cols * SIDE]; ranks.len() / block_cols * SIDE];
    for (pos, &rank) in ranks.iter().enumerate() {
        let top = pos / block_cols * SIDE;
        let left = pos % block_cols * SIDE;
        for index in unrank_block(rank)? {
            cells[top + index / SIDE][left + index % SIDE] = true;
        }
    }
    Ok(cells)
}

pub fn rank_to_pattern(rank: u64) -> Result<[[bool; SIDE]; SIDE], &'static str> {
    let mut pattern = [[false; SIDE]; SIDE];
    for index in unrank_block(rank)? {
        pattern[index / SIDE][index % SIDE] = true;
    }
    Ok(pattern)
}

pub fn pattern_to_rank(pattern: &[[bool; SIDE]; SIDE]) -> Result<u64, &'static str> {
    let black: Vec<_> = pattern
        .iter()
        .flatten()
        .enumerate()
        .filter_map(|(index, &cell)| cell.then_some(index))
        .collect();
    rank_block(&black)
}
