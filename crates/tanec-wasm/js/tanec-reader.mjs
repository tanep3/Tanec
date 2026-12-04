// Reference loader for tanec-wasm (crates/tanec-wasm).
// Works in Node (>=18) and in the browser: pass the .wasm bytes as a
// Uint8Array/ArrayBuffer, or a URL string (browser fetch).
//
//   const reader = await loadTanecReader(wasmBytes);
//   reader.version();                       // "tanec-wasm 0.2.0"
//   const r = reader.readPhoto(gray, w, h); // gray: Uint8Array, w*h bytes
//   // r.ok === true  -> r.payload (Uint8Array, the container bytes),
//   //                   r.bands_found, r.band_numbers_ok, r.erasures,
//   //                   r.slots, r.k, r.quarter_turns, r.payload_len
//   // r.ok === false -> r.stage, r.reason (show these in the page log)
//
// Batch reading (v0.3.2; margin-weighted accumulation with
// best-frame blocks since v0.3.3): combine several frames' sampled
// cell-score grids before decoding — sensor noise is independent
// between frames, the sheet is not. Pass plainAverage: true to
// accReset for the v0.3.2 plain average (A/B comparison).
//   reader.accReset({ skipRotation: true, slotsHint: 44, kHint: 8 });
//   const a = reader.accAdd(gray, w, h);
//   // a.accumulated === true  -> the frame's score grid was averaged in
//   // a.accumulated === false -> a.stage, a.reason (frame skipped)
//   const r = reader.accDecode();
//   // same result shape as readPhoto, plus r.frames_used and
//   // r.frames_skipped.
//
// Fast path for live camera frames (upright, known sheet size):
//   const f = reader.readPhotoOpts(gray, w, h,
//     { skipRotation: true, slotsHint: 44, kHint: 8 });
//   // same result shape as readPhoto.

export async function loadTanecReader(source) {
  let bytes = source;
  if (typeof source === "string") {
    bytes = await (await fetch(source)).arrayBuffer();
  }
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const ex = instance.exports;
  const mem = ex.memory;

  const u8 = () => new Uint8Array(mem.buffer);
  const view = () => new DataView(mem.buffer);

  function version() {
    const ptr = ex.tanec_version_ptr();
    const len = ex.tanec_version_len();
    return new TextDecoder().decode(u8().subarray(ptr, ptr + len));
  }

  function parseResult(resPtr) {
    // Result buffer: [u32 total][u8 status][u32 jsonLen][json][payload]
    const total = view().getUint32(resPtr, true);
    const status = u8()[resPtr + 4];
    const jsonLen = view().getUint32(resPtr + 5, true);
    const jsonStart = resPtr + 9;
    const meta = JSON.parse(
      new TextDecoder().decode(u8().subarray(jsonStart, jsonStart + jsonLen))
    );
    let payload = null;
    if (status === 1) {
      const pStart = jsonStart + jsonLen;
      payload = u8().slice(pStart, pStart + meta.payload_len);
    }
    ex.tanec_free(resPtr, total);
    return { ...meta, payload };
  }

  function callReader(gray, width, height, invoke) {
    if (gray.length !== width * height) {
      throw new Error(`gray length ${gray.length} != ${width}x${height}`);
    }
    const inPtr = ex.tanec_alloc(gray.length);
    u8().set(gray, inPtr);
    const resPtr = invoke(inPtr, gray.length, width, height);
    ex.tanec_free(inPtr, gray.length);
    return parseResult(resPtr);
  }

  function readPhoto(gray, width, height) {
    return callReader(gray, width, height, (ptr, len, w, h) =>
      ex.tanec_read_photo(ptr, len, w, h)
    );
  }

  function readPhotoOpts(gray, width, height, opts = {}) {
    const flags = (opts.skipRotation ? 1 : 0) | (opts.plainAverage ? 2 : 0);
    const sHint = opts.slotsHint ?? 0;
    const kHint = opts.kHint ?? 0;
    return callReader(gray, width, height, (ptr, len, w, h) =>
      ex.tanec_read_photo_opts(ptr, len, w, h, flags, sHint, kHint)
    );
  }

  function accReset(opts = {}) {
    ex.tanec_acc_reset(
      (opts.skipRotation ? 1 : 0) | (opts.plainAverage ? 2 : 0),
      opts.slotsHint ?? 0,
      opts.kHint ?? 0
    );
  }

  function accAdd(gray, width, height) {
    return callReader(gray, width, height, (ptr, len, w, h) =>
      ex.tanec_acc_add(ptr, len, w, h)
    );
  }

  function accDecode() {
    return parseResult(ex.tanec_acc_decode());
  }

  return { version, readPhoto, readPhotoOpts, accReset, accAdd, accDecode };
}
