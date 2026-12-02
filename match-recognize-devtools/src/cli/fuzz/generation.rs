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

//! Engine-free generation of reproducible SQL corpora.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::json;

use super::{FuzzArgs, runner, trino_compatibility_required};
use crate::cli::CommonArgs;
use crate::fuzzer::QueryGenerator;

pub(super) fn write_corpus(
    args: &FuzzArgs,
    common: &CommonArgs,
    start_seed: u64,
    directory: &Path,
) -> Result<()> {
    start_seed
        .checked_add(args.iterations.saturating_sub(1))
        .context("seed range overflows u64")?;
    let specs = args.engine_args.resolve_profiles()?;
    let trino_compatible = trino_compatibility_required(&specs);
    std::fs::create_dir_all(directory)?;
    let mut entries = Vec::new();
    let mut observed_features = HashSet::new();
    for offset in 0..args.iterations {
        let seed = start_seed + offset;
        let precedence = runner::should_use_precedence(args, seed);
        let mut generator =
            QueryGenerator::new_for_dataset(seed, precedence, common.dataset)
                .with_profile(args.profile)
                .with_define_generation(args.define_generation())
                .with_trino_compatibility(trino_compatible);
        let query = generator.generate_query();
        let feature_tags: Vec<_> = generator
            .query_metadata
            .as_ref()
            .map(|metadata| {
                metadata
                    .feature_tags()
                    .iter()
                    .map(|tag| tag.name())
                    .collect()
            })
            .unwrap_or_default();
        observed_features.extend(feature_tags.iter().copied());
        let filename = format!("seed_{seed}.sql");
        std::fs::write(directory.join(&filename), query)?;
        entries.push(json!({
            "seed": seed,
            "file": filename,
            "precedence": precedence,
            "feature_tags": feature_tags,
        }));
    }
    let manifest = json!({
        "generator_version": 2,
        "define_generation": args.define_generation().name(),
        "dataset": common.dataset.dir_name(),
        "profile": args.profile.name(),
        "trino_compatible": trino_compatible,
        "queries": entries,
    });
    std::fs::write(
        directory.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    for required in &args.required_features {
        anyhow::ensure!(
            observed_features.contains(required.name()),
            "generated corpus did not exercise required feature '{}'",
            required.name()
        );
    }
    println!(
        "Generated {} queries with {} DEFINEs in {} without initializing engines",
        entries.len(),
        args.define_generation().name(),
        directory.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzzer::DefineGeneration;

    #[test]
    fn generated_manifest_replays_requested_seeds_and_forced_precedence() {
        let directory = tempfile::tempdir().unwrap();
        let args = FuzzArgs {
            define_generation: Some(DefineGeneration::Static),
            iterations: 3,
            precedence: true,
            ..Default::default()
        };
        let common = CommonArgs::default();
        write_corpus(&args, &common, 100, directory.path()).unwrap();
        let manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join("manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest["define_generation"], "static");
        assert_eq!(manifest["dataset"], "tpch");
        assert_eq!(manifest["profile"], "balanced");
        assert_eq!(manifest["trino_compatible"], false);
        let entries = manifest["queries"].as_array().unwrap();
        assert_eq!(
            entries
                .iter()
                .map(|entry| entry["seed"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            [100, 101, 102]
        );
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 4);
        for (entry, seed) in entries.iter().zip([100, 101, 102]) {
            assert_eq!(entry["file"], format!("seed_{seed}.sql"));
            assert_eq!(entry["precedence"], true);
            let expected = QueryGenerator::new_for_dataset(seed, true, common.dataset)
                .with_define_generation(DefineGeneration::Static)
                .generate_query();
            assert_eq!(
                std::fs::read_to_string(
                    directory.path().join(format!("seed_{seed}.sql"))
                )
                .unwrap(),
                expected
            );
        }
    }
}
