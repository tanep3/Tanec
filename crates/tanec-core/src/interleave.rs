pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let value = *state;
    let value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
    value ^ (value >> 31)
}

/// Return source indices in physical order.
pub fn permutation(block_rows: usize, block_cols: usize) -> Vec<usize> {
    assert!(
        [block_rows, block_cols]
            .into_iter()
            .all(|size| size != 0 && u32::try_from(size).is_ok()),
        "block dimensions must be positive unsigned 32-bit integers"
    );
    let mut state = ((block_rows as u64) << 32) | block_cols as u64;
    let mut order: Vec<_> = (0..block_rows
        .checked_mul(block_cols)
        .expect("block grid is too large"))
        .collect();
    for index in (1..order.len()).rev() {
        let size = (index + 1) as u64;
        let cutoff = size.wrapping_neg() % size;
        let swap = loop {
            let value = splitmix64(&mut state);
            if value >= cutoff {
                break (value % size) as usize;
            }
        };
        order.swap(index, swap);
    }
    order
}

pub fn inverse_permutation(order: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; order.len()];
    for (dest, &source) in order.iter().enumerate() {
        inverse[source] = dest;
    }
    inverse
}

pub fn permute<T: Clone>(values: &[T], order: &[usize]) -> Vec<T> {
    assert_eq!(
        values.len(),
        order.len(),
        "permutation and values must have the same length"
    );
    order.iter().map(|&source| values[source].clone()).collect()
}
