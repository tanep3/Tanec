pub mod cells;
pub mod codec;
pub mod container;
mod img;
pub mod interleave;
mod reader;
pub mod syncband;

pub use cells::SIDE;
pub use codec::{
    analyze_erasures, crc32c, decode_payload, decode_payload_with_alternates, encode_payload,
    rank_block, unrank_block, ErasureAnalysis, BLACK_COUNT, BLOCK_BITS, BLOCK_LIMIT,
    MAX_FREE_VARIABLES,
};
pub use reader::{
    read_photo, read_photo_batch, read_photo_with_options, BatchReader, GrayView, ReadError,
    ReadOptions, ReadReport, BLOCK_COLS, FRAME_INSET, MIN_MARGIN, PAD, PITCH,
};
pub use syncband::{
    end_band, number_field_rows, read_number_field, start_band, sync_band, timing_row, COLS,
};
