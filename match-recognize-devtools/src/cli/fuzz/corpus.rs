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

//! Formats and saves reproducible SQL cases from non-pass fuzz outcomes.

use std::fs;
use std::io::Write;
use std::path::PathBuf;

use anyhow::Result;

use super::FuzzArgs;
use super::minimizer::CorpusMinimization;
use super::report::reproduction_command;
use crate::cli::CommonArgs;
use crate::cli::engines::EngineSpec;
use crate::fuzzer::QueryFeatureTag;

/// Settings needed to format and save a fuzz case.
pub(super) struct CorpusContext<'a> {
    pub(super) args: &'a FuzzArgs,
    pub(super) common: &'a CommonArgs,
    pub(super) engine_specs: &'a [EngineSpec],
}

/// Data written for one saved fuzz case.
pub(super) struct CorpusArtifact<'a> {
    pub(super) outcome: &'a str,
    pub(super) seed: u64,
    pub(super) query: &'a str,
    pub(super) detail: &'a str,
    pub(super) feature_tags: &'a [QueryFeatureTag],
    pub(super) minimization: Option<&'a CorpusMinimization>,
}

pub(super) fn write_failure_corpus(
    context: CorpusContext<'_>,
    artifact: CorpusArtifact<'_>,
) -> Result<Option<PathBuf>> {
    let args = context.args;
    let seed = artifact.seed;
    if args.no_failure_corpus {
        return Ok(None);
    }

    let outcome_dir = args.failure_corpus.join(artifact.outcome);
    fs::create_dir_all(&outcome_dir)?;
    let content = format_failure_corpus_entry(context, artifact);
    // Reserve a fresh name atomically, including for concurrent fuzz runs.
    let mut file = tempfile::Builder::new()
        .prefix(&format!("seed_{seed}_{}_", args.profile.name()))
        .suffix(".sql")
        .tempfile_in(outcome_dir)?;
    file.write_all(content.as_bytes())?;
    let (_, path) = file.keep()?;
    Ok(Some(path))
}

pub(super) fn format_failure_corpus_entry(
    context: CorpusContext<'_>,
    artifact: CorpusArtifact<'_>,
) -> String {
    let CorpusContext {
        args,
        common,
        engine_specs,
    } = context;
    let CorpusArtifact {
        outcome,
        seed,
        query,
        detail,
        feature_tags,
        minimization,
    } = artifact;
    let engines = engine_specs
        .iter()
        .map(EngineSpec::to_profile_selector)
        .collect::<Vec<_>>()
        .join(", ");
    let features = feature_tags
        .iter()
        .map(|feature| feature.name())
        .collect::<Vec<_>>()
        .join(", ");
    let reproduction = reproduction_command(seed, args, common, engine_specs);

    let mut out = String::new();
    push_sql_comment(&mut out, "matchtool fuzz corpus artifact");
    push_sql_comment(&mut out, "generator-version: 2");
    push_sql_comment(
        &mut out,
        &format!("define-generation: {}", args.define_generation().name()),
    );
    push_sql_comment(&mut out, &format!("outcome: {outcome}"));
    push_sql_comment(&mut out, &format!("seed: {seed}"));
    push_sql_comment(&mut out, &format!("profile: {}", args.profile.name()));
    push_sql_comment(&mut out, &format!("dataset: {}", common.dataset.dir_name()));
    push_sql_comment(&mut out, &format!("scale-factor: {}", common.scale_factor));
    push_sql_comment(&mut out, &format!("timeout: {}", common.timeout));
    if let Some(partitions) = common.partitions {
        push_sql_comment(&mut out, &format!("partitions: {partitions}"));
    }
    if let Some(batch_size) = common.batch_size {
        push_sql_comment(&mut out, &format!("batch-size: {batch_size}"));
    }
    push_sql_comment(&mut out, &format!("engines: {engines}"));
    push_sql_comment(&mut out, &format!("features: {features}"));
    if let Some(minimization) = minimization {
        push_sql_comment(
            &mut out,
            &format!(
                "minimized-input-limit: {} -> {}",
                minimization.original_input_limit, minimization.minimized_input_limit
            ),
        );
    }
    push_sql_comment(&mut out, &format!("reproduce: {reproduction}"));
    push_sql_comment(&mut out, "detail:");
    for line in detail.lines() {
        push_sql_comment(&mut out, line);
    }
    out.push('\n');
    out.push_str(query);
    out.push('\n');
    out
}

fn push_sql_comment(out: &mut String, line: &str) {
    out.push_str("-- ");
    out.push_str(line);
    out.push('\n');
}
