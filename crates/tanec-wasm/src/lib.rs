//! Browser WASM wrapper for the Tanec photo reader.
//!
//! Raw `extern "C"` exports (no wasm-bindgen) so the module stays
//! dependency-light and the JS side is a small hand-rolled loader
//! (see `js/tanec-reader.mjs`, which is also the reference for the
//! memory protocol below).
//!
//! Memory protocol
//! ---------------
//! * The caller allocates an input buffer with `tanec_alloc(len)`,
//!   writes `width * height` grayscale bytes (row-major, 1 byte per
//!   pixel) into it, and passes the pointer to `tanec_read_photo`.
//!   The caller still owns the input buffer and releases it with
//!   `tanec_free(ptr, len)` after the call.
//! * `tanec_read_photo` returns a pointer to a result buffer:
//!     bytes 0..4   u32 LE  total buffer length (including these 4)
//!     byte  4      u8      status: 1 = decoded, 0 = error
//!     bytes 5..9   u32 LE  JSON metadata length `n`
//!     bytes 9..9+n         JSON metadata (UTF-8, see below)
//!     bytes 9+n..          payload (container) bytes, success only
//!   The caller reads the total length from the first 4 bytes, copies
//!   out what it needs, then releases the buffer with
//!   `tanec_free(ptr, total_len)`.
//! * Success JSON: {"ok":true,"version":...,"bands_found":N,
//!   "band_numbers_ok":bool,"erasures":N,"slots":N,"k":N,
//!   "quarter_turns":N,"payload_len":N}
//!   `quarter_turns` is the orientation the reader applied internally
//!   (0..3 clockwise quarter turns relative to the input pixels).
//! * Error JSON: {"ok":false,"version":...,"stage":"bands"|...,
//!   "reason":"..."} — `stage`/`reason` come straight from
//!   tanec-core's ReadError so the page log can show where it failed.
//!
//! `tanec_read_photo_opts(ptr, len, width, height, flags, s_hint,
//! k_hint)` is the fast path for live camera frames: same result
//! buffer, but the caller controls the search effort. `flags` bit 0
//! skips the orientation search (frames arrive upright), `s_hint`
//! (0 = none) is the expected total slot count (tried first, search
//! narrowed to hint +/- 1), and `k_hint` (0 = none) is the expected
//! sync-band spacing K (tried first).

use tanec_core::{read_photo_with_options, GrayView, ReadOptions};

const VERSION: &str = concat!("tanec-wasm ", env!("CARGO_PKG_VERSION"));

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn result_buffer(status: u8, json: &str, payload: &[u8]) -> *mut u8 {
    let total = 9 + json.len() + payload.len();
    let mut buf: Vec<u8> = Vec::with_capacity(total);
    buf.extend_from_slice(&(total as u32).to_le_bytes());
    buf.push(status);
    buf.extend_from_slice(&(json.len() as u32).to_le_bytes());
    buf.extend_from_slice(json.as_bytes());
    buf.extend_from_slice(payload);
    debug_assert_eq!(buf.len(), total);
    buf.shrink_to_fit();
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Allocate `len` bytes of wasm memory for the caller to fill.
/// Release with `tanec_free(ptr, len)`.
#[no_mangle]
pub extern "C" fn tanec_alloc(len: usize) -> *mut u8 {
    let mut v: Vec<u8> = Vec::with_capacity(len);
    let ptr = v.as_mut_ptr();
    std::mem::forget(v);
    ptr
}

/// Release a buffer obtained from `tanec_alloc` (capacity `len`) or a
/// result buffer from `tanec_read_photo` (capacity = the total length
/// stored in its first 4 bytes).
///
/// # Safety
/// `ptr`/`len` must be exactly a pair handed out by this module and
/// not yet freed.
#[no_mangle]
pub extern "C" fn tanec_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _ = Vec::from_raw_parts(ptr, 0, len);
    }
}

/// Pointer to the static version string (not NUL-terminated; pair
/// with `tanec_version_len`). Do not free.
#[no_mangle]
pub extern "C" fn tanec_version_ptr() -> *const u8 {
    VERSION.as_ptr()
}

/// Length of the version string at `tanec_version_ptr`.
#[no_mangle]
pub extern "C" fn tanec_version_len() -> usize {
    VERSION.len()
}

fn run_read(ptr: *const u8, len: usize, width: u32, height: u32, options: &ReadOptions) -> *mut u8 {
    let expected = (width as usize).saturating_mul(height as usize);
    if len != expected {
        let json = format!(
            "{{\"ok\":false,\"version\":\"{}\",\"stage\":\"input\",\"reason\":\"gray buffer length {} != width*height {}\"}}",
            VERSION, len, expected
        );
        return result_buffer(0, &json, &[]);
    }
    let data = unsafe { std::slice::from_raw_parts(ptr, len) };
    let view = GrayView {
        width: width as usize,
        height: height as usize,
        data,
    };
    match read_photo_with_options(&view, options) {
        Ok(r) => {
            let json = format!(
                "{{\"ok\":true,\"version\":\"{}\",\"bands_found\":{},\"band_numbers_ok\":{},\"erasures\":{},\"slots\":{},\"k\":{},\"quarter_turns\":{},\"payload_len\":{}}}",
                VERSION,
                r.bands_found,
                r.band_numbers_ok,
                r.erasures,
                r.total_slots,
                r.k,
                r.quarter_turns,
                r.payload.len()
            );
            result_buffer(1, &json, &r.payload)
        }
        Err(e) => {
            let json = format!(
                "{{\"ok\":false,\"version\":\"{}\",\"stage\":\"{}\",\"reason\":\"{}\"}}",
                VERSION,
                json_escape(&e.stage),
                json_escape(&e.reason)
            );
            result_buffer(0, &json, &[])
        }
    }
}

/// Decode one photo with the full default search. `ptr`/`len`
/// describe a grayscale buffer of `width * height` bytes. Returns a
/// result buffer (see module docs).
///
/// # Safety
/// `ptr` must point to `len` readable bytes.
#[no_mangle]
pub extern "C" fn tanec_read_photo(ptr: *const u8, len: usize, width: u32, height: u32) -> *mut u8 {
    run_read(ptr, len, width, height, &ReadOptions::default())
}

/// Decode one photo with caller-controlled search effort — the fast
/// path for live camera frames, which arrive upright at a known
/// sheet size. Result buffer layout is identical to
/// `tanec_read_photo`.
///
/// * `flags` bit 0: skip the orientation search (upright only) and
///   run the camera gate first: frames with no plausible sheet
///   (ink quad, aspect, ink coverage) are rejected at stage "gate"
///   before the expensive stages run. The gate does not search for
///   the sync lattice; that stays with the main pipeline.
/// * `s_hint`: expected total slot count, 0 = no hint. Tried first;
///   the slot search narrows to hint +/- 1.
/// * `k_hint`: expected sync-band spacing K, 0 = no hint. Tried
///   before the defaults (8, 4, 16).
///
/// # Safety
/// Same as `tanec_read_photo`.
#[no_mangle]
pub extern "C" fn tanec_read_photo_opts(
    ptr: *const u8,
    len: usize,
    width: u32,
    height: u32,
    flags: u32,
    s_hint: u32,
    k_hint: u32,
) -> *mut u8 {
    let options = ReadOptions {
        skip_rotation: flags & 1 != 0,
        slots_hint: (s_hint > 0).then_some(s_hint as usize),
        k_hint: (k_hint > 0).then_some(k_hint as usize),
        camera_gate: flags & 1 != 0,
    };
    run_read(ptr, len, width, height, &options)
}
