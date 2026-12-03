// Reference loader for tanec-wasm (crates/tanec-wasm).
// Works in Node (>=18) and in the browser: pass the .wasm bytes as a
// Uint8Array/ArrayBuffer, or a URL string (browser fetch).
//
//   const reader = await loadTanecReader(wasmBytes);
//   reader.version();                       // "tanec-wasm 0.1.0"
//   const r = reader.readPhoto(gray, w, h); // gray: Uint8Array, w*h bytes
//   // r.ok === true  -> r.payload (Uint8Array, the container bytes),
//   //                   r.bands_found, r.band_numbers_ok, r.erasures,
//   //                   r.slots, r.k, r.quarter_turns, r.payload_len
//   // r.ok === false -> r.stage, r.reason (show these in the page log)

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

  function readPhoto(gray, width, height) {
    if (gray.length !== width * height) {
      throw new Error(`gray length ${gray.length} != ${width}x${height}`);
    }
    const inPtr = ex.tanec_alloc(gray.length);
    u8().set(gray, inPtr);
    const resPtr = ex.tanec_read_photo(inPtr, gray.length, width, height);
    ex.tanec_free(inPtr, gray.length);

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

  return { version, readPhoto };
}
