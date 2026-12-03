use std::fmt;

use sha2::{Digest, Sha256};

use crate::codec::crc32c;

pub const GENERIC_FILE: u16 = 0x0202;
pub const METADATA: u16 = 0x0005;
pub const PROGRAM: u16 = 0x0001;
pub const PLAY: u8 = 0x01;
pub const END: u8 = 0x00;

const CATALOG: u16 = 0x0001;
const DOCUMENT_ID: u16 = 0x0002;
const TITLE: u16 = 0x0001;
const FORMAT_MASK: u16 = 0x3FFF;
const REQUIRED: u16 = 0x8000;
const TLV_HEADER: usize = 6;
const CHUNK_HEADER: usize = 20;
const FOOTER_SIZE: usize = 12;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Container {
    pub segments: Vec<Segment>,
    pub program: Vec<Instruction>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub type_id: u16,
    pub body: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Instruction {
    pub opcode: u8,
    pub segment_number: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainerError(pub String);

impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ContainerError {}

impl From<&str> for ContainerError {
    fn from(message: &str) -> Self {
        Self(message.into())
    }
}

fn be16(bytes: &[u8]) -> u16 {
    u16::from_be_bytes(bytes.try_into().unwrap())
}

fn be32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes(bytes.try_into().unwrap())
}

fn utf8<'a>(bytes: &'a [u8], label: &str) -> Result<&'a str, ContainerError> {
    std::str::from_utf8(bytes).map_err(|_| ContainerError(format!("invalid UTF-8 in {label}")))
}

pub fn parse_file_segment(mut body: &[u8]) -> Result<(&str, &str, &[u8]), ContainerError> {
    let mut fields = [""; 2];
    for (field, label) in fields.iter_mut().zip(["MIME type", "filename"]) {
        let length = body
            .get(..2)
            .ok_or_else(|| ContainerError(format!("truncated generic file {label} length")))?;
        let (value, rest) = body[2..]
            .split_at_checked(be16(length) as usize)
            .ok_or_else(|| ContainerError(format!("truncated generic file {label}")))?;
        *field = utf8(value, label)?;
        body = rest;
    }
    Ok((fields[0], fields[1], body))
}

struct Entry<'a> {
    offset: usize,
    kind: u16,
    body: &'a [u8],
}

fn entries<'a>(
    data: &'a [u8],
    start: usize,
    end: usize,
    label: &'static str,
    limit: usize,
) -> impl Iterator<Item = Result<Entry<'a>, ContainerError>> {
    let mut count = 0;
    let mut offset = start;
    std::iter::from_fn(move || {
        if offset >= end {
            return None;
        }
        let next = || {
            if count == limit {
                return Err(ContainerError(format!("too many {label} entries")));
            }
            let header = data[offset..end]
                .get(..TLV_HEADER)
                .ok_or_else(|| ContainerError(format!("truncated {label} header")))?;
            let body = data[offset + TLV_HEADER..end]
                .get(..be32(&header[2..]) as usize)
                .ok_or_else(|| ContainerError(format!("truncated {label} body")))?;
            Ok(Entry {
                offset,
                kind: be16(&header[..2]),
                body,
            })
        };
        let entry = next();
        offset = entry
            .as_ref()
            .map_or(end, |item| offset + TLV_HEADER + item.body.len());
        count += 1;
        Some(entry)
    })
}

fn parse_program(body: &[u8], segment_count: usize) -> Result<Vec<Instruction>, ContainerError> {
    if body.first() != Some(&1) {
        return Err("unsupported or missing program version".into());
    }
    let mut program = Vec::new();
    let mut remaining = &body[1..];
    for _ in 0..256 {
        if remaining.is_empty() {
            return Err("program is missing END".into());
        }
        let &[opcode, arg_length, ref after_header @ ..] = remaining else {
            return Err("truncated program instruction header".into());
        };
        let (args, rest) = after_header
            .split_at_checked(arg_length as usize)
            .ok_or("truncated program instruction arguments")?;
        remaining = rest;
        match opcode {
            END => {
                if !args.is_empty() || !remaining.is_empty() {
                    return Err("invalid END instruction".into());
                }
                program.push(Instruction {
                    opcode,
                    segment_number: None,
                });
                return Ok(program);
            }
            PLAY => {
                if args.len() != 2 {
                    return Err("invalid PLAY argument length".into());
                }
                let number = be16(args);
                if number as usize >= segment_count {
                    return Err("PLAY segment number is out of range".into());
                }
                program.push(Instruction {
                    opcode,
                    segment_number: Some(number),
                });
            }
            _ if opcode & 0x80 != 0 || opcode <= 0x06 => {
                return Err(ContainerError(format!(
                    "unsupported program opcode 0x{opcode:02x}"
                )));
            }
            _ => {}
        }
    }
    Err("program exceeds 256 instructions".into())
}

pub fn parse_container(payload: &[u8]) -> Result<Container, ContainerError> {
    if payload.len() < CHUNK_HEADER {
        return Err("truncated chunk header".into());
    }
    if be16(&payload[..2]) != 0x5451 {
        return Err("unsupported chunk identifier or version".into());
    }
    if be16(&payload[10..12]) != 1 || be16(&payload[12..14]) != 1 {
        return Err("single-code chunk requires number and total count of 1".into());
    }
    let stream = &payload[CHUNK_HEADER..];
    if be16(&payload[18..20]) as usize != stream.len() {
        return Err("chunk length does not match payload".into());
    }
    if be32(&payload[14..18]) as usize != stream.len() {
        return Err("stream length does not match single chunk length".into());
    }
    let footer = stream
        .len()
        .checked_sub(FOOTER_SIZE)
        .ok_or("truncated footer")?;
    if &stream[footer + 8..] != b"TNCE" {
        return Err("bad footer magic, expected TNCE".into());
    }
    let mut zeroed = stream.to_vec();
    zeroed[footer + 4..footer + 8].fill(0);
    if crc32c(&zeroed) != be32(&stream[footer + 4..footer + 8]) {
        return Err("whole-document CRC-32C mismatch".into());
    }
    let trailer_start = be32(&stream[footer..footer + 4]) as usize;
    if trailer_start > footer {
        return Err("trailer offset is outside the stream body".into());
    }

    let records =
        entries(stream, 0, trailer_start, "segment", 1024).collect::<Result<Vec<_>, _>>()?;
    let mut catalog = Vec::new();
    for record in &records {
        catalog.extend(record.kind.to_be_bytes());
        catalog.extend((record.offset as u32).to_be_bytes());
        catalog.extend((record.body.len() as u32).to_be_bytes());
    }
    let mut catalog_found = false;
    let mut document_id = None;
    for item in entries(stream, trailer_start, footer, "trailer", 256) {
        let item = item?;
        match item.kind & FORMAT_MASK {
            CATALOG => {
                if catalog_found || item.body != catalog {
                    return Err("segment catalog does not match the stream or is duplicated".into());
                }
                catalog_found = true;
            }
            DOCUMENT_ID => {
                if document_id.is_some() {
                    return Err("duplicate document ID".into());
                }
                if item.body.len() != 32 {
                    return Err("document ID must be a 32-byte SHA-256 digest".into());
                }
                document_id = Some(item);
            }
            _ if item.kind & REQUIRED != 0 => {
                return Err(ContainerError(format!(
                    "unsupported required trailer item 0x{:04x}",
                    item.kind
                )));
            }
            _ => {}
        }
    }
    if let Some(item) = document_id {
        let mut hash = Sha256::new();
        hash.update(&stream[..item.offset]);
        hash.update(&stream[item.offset + TLV_HEADER + item.body.len()..footer]);
        if hash.finalize()[..] != *item.body {
            return Err("document ID mismatch".into());
        }
    }

    let mut segments = Vec::with_capacity(records.len());
    let mut program = Vec::new();
    for record in &records {
        match record.kind & FORMAT_MASK {
            GENERIC_FILE => {
                parse_file_segment(record.body)?;
            }
            METADATA => {
                for item in entries(
                    record.body,
                    0,
                    record.body.len(),
                    "metadata",
                    record.body.len(),
                ) {
                    let item = item?;
                    if item.kind == TITLE {
                        utf8(item.body, "metadata title")?;
                    }
                }
            }
            PROGRAM => {
                if !program.is_empty() {
                    return Err("multiple program segments".into());
                }
                program = parse_program(record.body, records.len())?;
            }
            _ if record.kind & REQUIRED != 0 => {
                return Err(ContainerError(format!(
                    "unsupported required segment 0x{:04x}",
                    record.kind
                )));
            }
            _ => {}
        }
        segments.push(Segment {
            type_id: record.kind,
            body: record.body.to_vec(),
        });
    }
    Ok(Container { segments, program })
}
