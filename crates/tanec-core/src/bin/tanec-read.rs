use std::{env, fmt::Write, fs, path::PathBuf, process::ExitCode};

use tanec_core::{
    container::{parse_container, parse_file_segment, Container, GENERIC_FILE},
    read_photo, GrayView, ReadError,
};

fn json_string(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0}'..='\u{1f}' => write!(out, "\\u{:04x}", ch as u32).unwrap(),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn print_container(container: &Container) {
    let segment_types: Vec<_> = container
        .segments
        .iter()
        .map(|segment| segment.type_id)
        .collect();
    let program: Vec<_> = container
        .program
        .iter()
        .map(|instruction| {
            let segment = instruction
                .segment_number
                .map_or("null".into(), |number| number.to_string());
            format!(
                r#"{{"opcode":{},"segment_number":{segment}}}"#,
                instruction.opcode
            )
        })
        .collect();
    let files: Vec<_> = container
        .segments
        .iter()
        .enumerate()
        .filter(|(_, segment)| segment.type_id & 0x3fff == GENERIC_FILE)
        .map(|(index, segment)| {
            let (mime, filename, data) =
                parse_file_segment(&segment.body).expect("validated file segment");
            format!(
                r#"{{"segment_number":{index},"mime":{},"filename":{},"data_len":{}}}"#,
                json_string(mime),
                json_string(filename),
                data.len()
            )
        })
        .collect();
    println!(
        r#"{{"segment_types":{segment_types:?},"program":[{}],"files":[{}]}}"#,
        program.join(","),
        files.join(",")
    );
}

fn run() -> Result<(), ReadError> {
    let error = |stage: &str, reason: &str| ReadError {
        stage: stage.into(),
        reason: reason.into(),
    };
    let mut paths = Vec::new();
    let mut show_container = false;
    for arg in env::args_os().skip(1) {
        if arg == "--container" {
            show_container = true;
        } else {
            paths.push(PathBuf::from(arg));
        }
    }
    if !(1..=2).contains(&paths.len()) {
        return Err(error(
            "input",
            "usage: tanec-read [--container] <image-path> [payload-out-path]",
        ));
    }
    let gray = image::open(&paths[0])
        .map_err(|_| error("input", "image_unreadable"))?
        .into_luma8();
    let report = read_photo(&GrayView {
        width: gray.width() as usize,
        height: gray.height() as usize,
        data: gray.as_raw(),
    })?;
    let container = if show_container {
        Some(parse_container(&report.payload).map_err(|err| error("container", &err.0))?)
    } else {
        None
    };
    if let Some(path) = paths.get(1) {
        fs::write(path, &report.payload).map_err(|err| error("output", &err.to_string()))?;
    }
    println!(
        concat!(
            r#"{{"ok":true,"bands_found":{},"band_numbers_ok":{},"erasures":{},"#,
            r#""total_slots":{},"k":{},"quarter_turns":{},"payload_len":{}}}"#
        ),
        report.bands_found,
        report.band_numbers_ok,
        report.erasures,
        report.total_slots,
        report.k,
        report.quarter_turns,
        report.payload.len(),
    );
    if let Some(container) = container {
        print_container(&container);
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            println!(
                r#"{{"ok":false,"reason":{},"stage":{}}}"#,
                json_string(&err.reason),
                json_string(&err.stage)
            );
            ExitCode::FAILURE
        }
    }
}
