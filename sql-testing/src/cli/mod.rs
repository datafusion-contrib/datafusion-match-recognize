// Licensed under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
//
// This product includes software developed at Datadog (https://www.datadoghq.com/) Copyright 2025-Present Datadog, Inc.

//! Reusable CLI output writing, input-overwrite protection, and ANSI/Unicode-safe
//! display formatting helpers for developer CLI binaries.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, hash_map::Entry};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// Create parent directories for `path` if non-empty.
pub fn prepare_output_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).with_context(|| {
            format!("Failed to create output directory: {}", parent.display())
        })?;
    }
    Ok(())
}

/// Ensure `output` does not alias any file in `input_paths` (preventing `-o`
/// from clobbering a `-q` query input file).
pub fn validate_output_path(
    output: &Path,
    input_paths: &BTreeSet<PathBuf>,
) -> Result<()> {
    if input_paths.is_empty() {
        return Ok(());
    }
    let metadata = match output.metadata() {
        Ok(metadata) if metadata.is_file() => metadata,
        Ok(_) => return Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(error)
                .with_context(|| format!("Checking output path {}", output.display()));
        }
    };
    for input in input_paths {
        let same_file = output_aliases_file(output, &metadata, input)
            .with_context(|| format!("Checking query input {}", input.display()))?;
        anyhow::ensure!(
            !same_file,
            "Output {} would overwrite query input {}",
            output.display(),
            input.display()
        );
    }
    Ok(())
}

#[cfg(unix)]
fn output_aliases_file(
    _output: &Path,
    output_metadata: &fs::Metadata,
    other: &Path,
) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;

    let other_metadata = other.metadata()?;
    Ok(output_metadata.dev() == other_metadata.dev()
        && output_metadata.ino() == other_metadata.ino())
}

#[cfg(windows)]
fn output_aliases_file(
    output: &Path,
    _output_metadata: &fs::Metadata,
    other: &Path,
) -> io::Result<bool> {
    same_file::is_same_file(output, other)
}

#[cfg(not(any(unix, windows)))]
fn output_aliases_file(
    output: &Path,
    _output_metadata: &fs::Metadata,
    other: &Path,
) -> io::Result<bool> {
    Ok(output.canonicalize()? == other.canonicalize()?)
}

/// Writes command output to stdout and, when requested, a raw file mirror.
pub struct OutputWriter {
    file: Option<fs::File>,
}

impl OutputWriter {
    /// Open an [`OutputWriter`] after validating parent directory & input aliases.
    pub fn open_prepared(output_path: Option<&Path>) -> Result<Self> {
        let file = if let Some(path) = output_path {
            Some(fs::File::create(path).with_context(|| {
                format!("Failed to create output file: {}", path.display())
            })?)
        } else {
            None
        };
        Ok(Self { file })
    }

    /// Write `text` to stdout and optionally to the output file.
    pub fn write(&mut self, text: &str) -> Result<()> {
        print!("{text}");
        io::stdout().flush()?;
        if let Some(file) = &mut self.file {
            file.write_all(text.as_bytes())?;
        }
        Ok(())
    }

    /// Write `styled` to stdout and `raw` (ANSI-free) to the output file.
    pub fn write_styled(&mut self, raw: &str, styled: &str) -> Result<()> {
        print!("{styled}");
        io::stdout().flush()?;
        if let Some(file) = &mut self.file {
            file.write_all(raw.as_bytes())?;
        }
        Ok(())
    }

    /// Flush stdout and the output file.
    pub fn flush(&mut self) -> Result<()> {
        io::stdout().flush()?;
        if let Some(file) = &mut self.file {
            file.flush()?;
        }
        Ok(())
    }
}

fn is_timeout_ms(elapsed_ms: f64) -> bool {
    elapsed_ms.is_infinite() || elapsed_ms > 1e15
}

/// Format elapsed milliseconds or styled `TIMEOUT`.
pub fn format_time_or_timeout(elapsed_ms: f64) -> String {
    if is_timeout_ms(elapsed_ms) {
        console::Style::new()
            .red()
            .bold()
            .apply_to("TIMEOUT")
            .to_string()
    } else {
        format!("{elapsed_ms:.2} ms")
    }
}

/// Format a speedup ratio (`other / df`) with green/red styling, or `-` on
/// timeout/non-positive values.
pub fn format_ratio_or_timeout(df_elapsed: f64, other_elapsed: f64) -> String {
    format_ratio_or_timeout_styled(df_elapsed, other_elapsed, false)
}

/// Format a speedup ratio with optional forced ANSI styling (for tests).
pub fn format_ratio_or_timeout_styled(
    df_elapsed: f64,
    other_elapsed: f64,
    force_styling: bool,
) -> String {
    if is_timeout_ms(df_elapsed)
        || is_timeout_ms(other_elapsed)
        || !df_elapsed.is_finite()
        || !other_elapsed.is_finite()
        || df_elapsed <= 0.0
        || other_elapsed <= 0.0
    {
        return "-".to_string();
    }
    let ratio = other_elapsed / df_elapsed;
    if !ratio.is_finite() {
        return "-".to_string();
    }
    let s = format!("{ratio:.2}x");
    let style = if ratio >= 1.05 {
        console::Style::new().green()
    } else if ratio <= 0.95 {
        console::Style::new().red()
    } else {
        return s;
    };
    let style = if force_styling {
        style.force_styling(true)
    } else {
        style
    };
    style.apply_to(s).to_string()
}

/// Truncate timing-table labels using terminal column widths and disambiguate
/// collisions with `[N]` prefixes.
pub fn format_query_labels<'a>(
    names: impl IntoIterator<Item = &'a str>,
    max_width: usize,
) -> Vec<String> {
    let names: Vec<_> = names.into_iter().collect();
    let mut labels: Vec<_> = names
        .iter()
        .map(|name| truncate_timing_label(name, max_width))
        .collect();
    let mut label_counts = HashMap::with_capacity(labels.len());
    for label in &labels {
        *label_counts.entry(label.clone()).or_insert(0usize) += 1;
    }

    let mut number = 1usize;
    for (name, label) in names.into_iter().zip(&mut labels) {
        if label_counts[label] == 1 {
            continue;
        }
        loop {
            let prefix = format!("[{number}] ");
            number += 1;
            let short_name =
                truncate_timing_label(name, max_width.saturating_sub(prefix.len()));
            if let Entry::Vacant(entry) =
                label_counts.entry(format!("{prefix}{short_name}"))
            {
                *label = entry.key().clone();
                entry.insert(1);
                break;
            }
        }
    }
    labels
}

/// Truncate `name` safely to at most `max_width` display columns.
pub fn truncate_timing_label(name: &str, max_width: usize) -> String {
    let ellipsis = &"..."[..max_width.min(3)];
    let label = console::truncate_str(name, max_width, ellipsis);
    if matches!(label, Cow::Borrowed(_))
        || console::measure_text_width(&label) <= max_width
    {
        return label.into_owned();
    }
    let prefix_width = max_width - ellipsis.len();
    let prefix_end = name
        .char_indices()
        .map(|(index, character)| index + character.len_utf8())
        .take_while(|&end| console::measure_text_width(&name[..end]) <= prefix_width)
        .last()
        .unwrap_or(0);
    format!("{}{ellipsis}", &name[..prefix_end])
}

/// Print a configuration line with emoji and label.
pub fn print_config_line(emoji: &str, label: &str, value: &str) {
    println!("  {emoji} {label}: {value}");
}

/// Print a configuration line with conditional emoji and text.
pub fn print_config_bool_line(
    condition: bool,
    emoji_true: &str,
    emoji_false: &str,
    label: &str,
    value_true: &str,
    value_false: &str,
) {
    let emoji = if condition { emoji_true } else { emoji_false };
    let value = if condition { value_true } else { value_false };
    println!("  {emoji} {label}: {value}");
}

/// Print a boxed section header.
pub fn print_box_header(title: &str, width: usize) {
    println!("{}", "═".repeat(width));
    println!("{title:^width$}");
    println!("{}", "═".repeat(width));
}

/// Print a summary stat line.
pub fn print_stat_line(emoji: &str, label: &str, value: impl std::fmt::Display) {
    println!("  {emoji} {label}: {value}");
}

/// Print an indented separator line.
pub fn print_separator(ch: char, width: usize) {
    println!("  {}", ch.to_string().repeat(width));
}
