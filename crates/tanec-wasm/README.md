# tanec-wasm

Browser WASM wrapper around `tanec-core`'s photo reader. The page
decodes a photo to grayscale pixels itself (canvas) and passes the raw
bytes in; the module returns the decoded Tanec container bytes plus
reading statistics. No image decoding happens inside the WASM.

## Build

```sh
cargo build -p tanec-wasm --target wasm32-unknown-unknown --profile wasm-release
# -> target/wasm32-unknown-unknown/wasm-release/tanec_wasm.wasm
```

The `wasm-release` profile (workspace root `Cargo.toml`) enables
LTO + `opt-level = "s"` + `panic = "abort"` for size.

## Exports and memory protocol

Raw `extern "C"` exports — no wasm-bindgen. See the doc comment at
the top of `src/lib.rs` for the exact result-buffer layout, and
`js/tanec-reader.mjs` for a reference loader that works in both
Node and the browser:

- `tanec_alloc(len) -> ptr` / `tanec_free(ptr, len)`
- `tanec_read_photo(ptr, len, width, height) -> result ptr`
- `tanec_read_photo_opts(ptr, len, width, height, flags, s_hint, k_hint) -> result ptr`
  — fast path for live camera frames: `flags` bit 0 skips the
  orientation search and runs the camera gate first (frames with no
  sheet quad or no lockable sync lattice are rejected at stage
  "gate"), `s_hint` (0 = none) is the expected total slot
  count (search narrowed to hint +/- 1), `k_hint` (0 = none) is the
  expected K (tried first). Same result buffer as `tanec_read_photo`.
- `tanec_version_ptr() / tanec_version_len()`

On failure the result JSON carries tanec-core's `stage` and `reason`
(e.g. stage `"bands"`) so the page can log exactly where reading
stopped.
