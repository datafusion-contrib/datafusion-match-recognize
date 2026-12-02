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

//! Output writing and console formatting helpers for matchtool.

use anyhow::{Context, Result};
use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Create the parent before checking aliases that could resolve once it exists.
pub(crate) fn prepare_output_parent(path: &Path) -> Result<()> {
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

/// Check file identity before opening a streaming output or writing a JSON result.
pub(super) fn validate_output_path(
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

/// Writes command output to stdout and, when requested, a file.
pub struct OutputWriter {
    file: Option<fs::File>,
}

impl OutputWriter {
    /// Open the output after the caller has created its parent and checked aliases.
    pub(crate) fn open_prepared(output_path: Option<&Path>) -> Result<Self> {
        let file = if let Some(path) = output_path {
            Some(fs::File::create(path).with_context(|| {
                format!("Failed to create output file: {}", path.display())
            })?)
        } else {
            None
        };
        Ok(Self { file })
    }

    /// Write text to stdout and optionally to the file.
    pub fn write(&mut self, text: &str) -> Result<()> {
        print!("{text}");
        io::stdout().flush()?;
        if let Some(file) = &mut self.file {
            file.write_all(text.as_bytes())?;
        }
        Ok(())
    }

    /// Write text with terminal styling.
    ///
    /// The styled version is written to stdout, while the original raw
    /// text is written to the file.
    pub fn write_styled(&mut self, raw: &str, styled: &str) -> Result<()> {
        print!("{styled}");
        io::stdout().flush()?;
        if let Some(file) = &mut self.file {
            file.write_all(raw.as_bytes())?;
        }
        Ok(())
    }

    /// Flush both stdout and the file (if any).
    pub fn flush(&mut self) -> Result<()> {
        io::stdout().flush()?;
        if let Some(file) = &mut self.file {
            file.flush()?;
        }
        Ok(())
    }
}

/// Print a configuration line with emoji and label.
pub fn print_config_line(emoji: &str, label: &str, value: &str) {
    println!("  {emoji} {label}: {value}");
}

/// Print a configuration line with conditional emoji based on a boolean.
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

/// Print a section separator with a title.
pub fn print_box_header(title: &str, width: usize) {
    println!("{}", "═".repeat(width));
    println!("{title:^width$}");
    println!("{}", "═".repeat(width));
}

/// Print a summary stat line with emoji.
pub fn print_stat_line(emoji: &str, label: &str, value: impl std::fmt::Display) {
    println!("  {emoji} {label}: {value}");
}

/// Print a separator line.
pub fn print_separator(char: char, width: usize) {
    println!("  {}", char.to_string().repeat(width));
}
