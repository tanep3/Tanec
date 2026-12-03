use std::collections::HashSet;

use tanec_core::{
    cells::{pattern_to_rank, rank_to_pattern},
    codec::{self, BLOCK_LIMIT},
    container::{parse_container, parse_file_segment, Instruction},
    interleave, syncband, BLOCK_COLS,
};

#[test]
fn timing_pattern_matches_reference() {
    let timing = syncband::timing_row();
    assert_eq!(syncband::timing_pattern_parameters(), (1, 32));
    assert_eq!(timing.iter().filter(|&&black| black).count(), 85);
    let bits: String = timing
        .iter()
        .map(|&black| if black { '1' } else { '0' })
        .collect();
    assert_eq!(
        bits,
        concat!(
            "001110110010010110100001010111000110100011010110100001110000001100",
            "1111100010001111000010001010111011000110110011010100001001000110",
            "000110111011100010001110110110010100011011100100010001",
        )
    );
}

#[test]
fn number_field_round_trips_and_detects_bad_parity() {
    for index in 0..=8 {
        let mut rows = syncband::number_field_rows(index);
        assert_eq!(syncband::read_number_field(&rows), Some(index));
        for row in &mut rows {
            for cell in &mut row[7 * BLOCK_COLS..] {
                *cell = !*cell;
            }
        }
        assert_eq!(syncband::read_number_field(&rows), None);
    }
}

#[test]
fn crc32c_check_value() {
    assert_eq!(codec::crc32c(b"123456789"), 0xE3069283);
}

#[test]
fn combinadics_and_patterns_round_trip() {
    let first: Vec<_> = (0..32).collect();
    assert_eq!(codec::rank_block(&first), Ok(0));
    assert_eq!(codec::unrank_block(0).unwrap().as_slice(), first);
    for rank in [0, 1, 1137, 1 << 33, BLOCK_LIMIT - 1] {
        let cells = codec::unrank_block(rank).unwrap();
        assert_eq!(codec::rank_block(&cells), Ok(rank));
        assert_eq!(pattern_to_rank(&rank_to_pattern(rank).unwrap()), Ok(rank));
    }
    assert!(codec::unrank_block(BLOCK_LIMIT).is_err());
    assert!(codec::rank_block(&(32..64).collect::<Vec<_>>()).is_err());
    assert!(codec::rank_block(&[0; 32]).is_err());
}

#[test]
fn pack_uses_msb_and_rejects_nonzero_padding() {
    let (mut blocks, padding) = codec::pack_bytes(b"\x80\x01\xff\x52\xc3\xe4\x00\x11");
    assert_eq!(blocks, [0x0800_1ff5_2c3e_4001, 1 << 56]);
    assert_eq!(padding, 56);
    assert_eq!(
        codec::unpack_bytes(&blocks, padding).unwrap(),
        b"\x80\x01\xff\x52\xc3\xe4\x00\x11"
    );
    blocks[1] |= 1;
    assert_eq!(
        codec::unpack_bytes(&blocks, padding),
        Err("nonzero padding bits")
    );
}

#[test]
fn scramble_is_an_involution() {
    let original = [0, 1, 0x0791_abcd_ba11_0f30, BLOCK_LIMIT - 1, 112];
    let scrambled = codec::scramble_blocks(&original);
    assert_ne!(scrambled, original);
    assert_eq!(codec::scramble_blocks(&scrambled), original);
}

fn frame(payload: &[u8], width: usize) -> Vec<Option<u64>> {
    codec::encode_payload(payload, width)
        .unwrap()
        .into_iter()
        .map(Some)
        .collect()
}

#[test]
fn codec_round_trips_byte_lengths_and_grid_widths() {
    let mut state = 0xC1D1_AA42_u32;
    for size in [0, 1, 7, 59, 156, 157, 158, 321, 5_000] {
        let data: Vec<_> = (0..size)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect();
        for width in [2, 8, BLOCK_COLS] {
            assert_eq!(
                codec::decode_payload(&frame(&data, width), width, &HashSet::new()).unwrap(),
                data
            );
        }
    }
}

#[test]
fn product_code_repairs_erasures_and_a_flipped_block() {
    let payload: Vec<_> = (0..1_000).map(|i| (i * 17) as u8).collect();
    let encoded = frame(&payload, BLOCK_COLS);
    for missing in [vec![0], vec![0, 1, BLOCK_COLS], vec![encoded.len() - 1]] {
        let mut damaged = encoded.clone();
        for &pos in &missing {
            damaged[pos] = None;
        }
        let erasures = missing.into_iter().collect();
        assert_eq!(
            codec::decode_payload(&damaged, BLOCK_COLS, &erasures).unwrap(),
            payload
        );
    }
    let mut damaged = encoded.clone();
    damaged[0] = damaged[0].map(|block| block ^ 0x1234);
    assert_eq!(
        codec::decode_payload(&damaged, BLOCK_COLS, &HashSet::new()).unwrap(),
        payload
    );
    // The erasure is in the flipped block's row. Only the column candidate
    // recovers the erasure accurately before correcting the flipped block.
    damaged[1] = None;
    assert_eq!(
        codec::decode_payload(&damaged, BLOCK_COLS, &HashSet::from([1])).unwrap(),
        payload
    );

    let missing = HashSet::from([0, 1, BLOCK_COLS, BLOCK_COLS + 1]);
    assert_eq!(
        codec::decode_payload(&encoded, BLOCK_COLS, &missing)
            .unwrap_err()
            .reason,
        "erasures_remain"
    );
}

#[test]
fn interleave_matches_python_and_inverts() {
    let order = interleave::permutation(2, 23);
    assert_eq!(
        order,
        [
            20, 16, 24, 26, 42, 0, 39, 19, 45, 21, 43, 6, 29, 8, 11, 5, 35, 31, 18, 15, 3, 28, 33,
            22, 32, 10, 9, 7, 34, 30, 2, 14, 27, 37, 13, 12, 36, 25, 17, 40, 23, 38, 44, 41, 1, 4,
        ]
    );
    let original: Vec<_> = (0..46).collect();
    let mut sorted = order.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, original);
    let physical = interleave::permute(&original, &order);
    assert_eq!(
        interleave::permute(&physical, &interleave::inverse_permutation(&order)),
        original
    );
}

#[test]
fn parse_python_container_and_verify_crc() {
    // Generated by experiments/exp2/container.py build_container with a zero link ID.
    let fixture = include_bytes!("reference-container.bin");
    let parsed = parse_container(fixture).unwrap();
    let types: Vec<_> = parsed
        .segments
        .iter()
        .map(|segment| segment.type_id)
        .collect();
    assert_eq!(types, [0x0202, 0x0005, 0x0001]);
    assert_eq!(
        parsed.program,
        [
            Instruction {
                opcode: 1,
                segment_number: Some(0)
            },
            Instruction {
                opcode: 0,
                segment_number: None
            },
        ]
    );
    let (mime, filename, data) = parse_file_segment(&parsed.segments[0].body).unwrap();
    assert_eq!(mime, "audio/midi");
    assert_eq!(filename, "fixture.mid");
    assert_eq!(data, b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x00\x60");

    let mut corrupted = fixture.to_vec();
    corrupted[30] ^= 1;
    assert_eq!(
        parse_container(&corrupted).unwrap_err().0,
        "whole-document CRC-32C mismatch"
    );
}
