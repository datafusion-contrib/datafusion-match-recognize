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

//! Capability-aware preflight for fuzz coverage of match-aware DEFINEs.

use super::*;

#[tokio::test]
async fn match_aware_generate_only_records_coverage() {
    let directory = tempfile::tempdir().unwrap();
    let args = FuzzArgs {
        define_generation: Some(DefineGeneration::MatchAware),
        generate_only: Some(directory.path().join("corpus")),
        profile: FuzzProfile::PathHistoryHeavy,
        required_features: vec![
            QueryFeatureTag::AggregateDefine,
            QueryFeatureTag::StatefulAggregateDefine,
            QueryFeatureTag::CrossSymbolAggregateDefine,
            QueryFeatureTag::PathHistoryReconstruction,
        ],
        iterations: 1,
        seed: Some(0),
        ..Default::default()
    };
    run(args, CommonArgs::default(), TrinoArgs::default())
        .await
        .unwrap();
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(directory.path().join("corpus/manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["define_generation"], "match-aware");
    assert_eq!(manifest["profile"], "path-history-heavy");
    assert_eq!(manifest["queries"].as_array().unwrap().len(), 1);
    for tag in [
        "aggregate-define",
        "stateful-aggregate-define",
        "cross-symbol-aggregate-define",
        "path-history-reconstruction",
    ] {
        assert!(
            manifest["queries"][0]["feature_tags"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!(tag))
        );
    }
    let query =
        std::fs::read_to_string(directory.path().join("corpus/seed_0.sql")).unwrap();
    assert!(
        query.contains("B AS SUM(A.l_suppkey) FILTER (WHERE A.l_suppkey >= 1) >= 1"),
        "{query}"
    );
}
