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

//! Result display formatting helpers for matchtool.

use std::borrow::Cow;
use std::collections::{HashMap, hash_map::Entry};

/// Check if a duration in milliseconds represents a timeout (`Duration::MAX`).
fn is_timeout_ms(elapsed_ms: f64) -> bool {
    elapsed_ms.is_infinite() || elapsed_ms > 1e15
}

/// Format elapsed time in milliseconds, or `TIMEOUT` if it represents a timeout.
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

/// Format a ratio (`other / df`) between two elapsed times, or `-` if either is
/// a timeout, non-positive, or non-finite.
pub fn format_ratio_or_timeout(df_elapsed: f64, other_elapsed: f64) -> String {
    format_ratio_or_timeout_styled(df_elapsed, other_elapsed, false)
}

pub(super) fn format_ratio_or_timeout_styled(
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

/// Format timing-table labels in row order, using terminal column widths.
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

    // Reserve every original display label before numbering collisions.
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

pub(super) fn truncate_timing_label(name: &str, max_width: usize) -> String {
    let ellipsis = &"..."[..max_width.min(3)];
    let label = console::truncate_str(name, max_width, ellipsis);
    if matches!(label, Cow::Borrowed(_))
        || console::measure_text_width(&label) <= max_width
    {
        return label.into_owned();
    }

    // Some emoji sequences are wider than the sum of their scalar widths.
    let prefix_width = max_width - ellipsis.len();
    let prefix_end = name
        .char_indices()
        .map(|(index, character)| index + character.len_utf8())
        .take_while(|&end| console::measure_text_width(&name[..end]) <= prefix_width)
        .last()
        .unwrap_or(0);
    format!("{}{ellipsis}", &name[..prefix_end])
}
