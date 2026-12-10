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

use super::*;
use datafusion::arrow::array::Int64Array;

#[tokio::test]
async fn scoped_first_inputs_keep_independent_candidate_histories() -> Result<()> {
    let ctx = context()?;
    assert_rewrite_preserves_results(
        &ctx,
        "WITH marked AS (SELECT ticks.*, TRUE AS marker, CAST(NULL AS BIGINT) AS extra FROM ticks)
         SELECT k, a, c, n, marker, extra FROM marked
         MATCH_RECOGNIZE (PARTITION BY p ORDER BY seq
           MEASURES FIRST(p) AS k, COUNT(A.p) AS a, COUNT(C.p) AS c, COUNT(*) AS n,
             FIRST(marker) AS marker, FIRST(extra) AS extra
           ONE ROW PER MATCH PATTERN ((A B) | (C D))
           DEFINE A AS v >= 10, B AS v <= FIRST(A.v),
             C AS v <= 3, D AS v >= FIRST(C.v))
         ORDER BY 1, 2, 3, 4",
    )
    .await
}

#[tokio::test]
async fn widened_register_inputs_agree_with_accumulators_on_nullable_columns()
-> Result<()> {
    let ctx = context()?;
    let setting = "match_recognize.diagnostics.disable_register_aggregate_backend";
    for (ty, reduction) in [
        ("Int8", "SUM"),
        ("Int16", "AVG"),
        ("Int32", "SUM"),
        ("UInt8", "SUM"),
        ("UInt16", "AVG"),
        ("UInt32", "SUM"),
        ("Float32", "AVG"),
    ] {
        let sql = format!(
            "WITH readings AS (SELECT p, seq, arrow_cast(CASE WHEN seq = 3 THEN NULL ELSE v END, '{ty}') AS val FROM ticks)
             SELECT k, first_seq, n FROM readings MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY seq MEASURES FIRST(p) AS k, FIRST(seq) AS first_seq, COUNT(*) AS n
                ONE ROW PER MATCH PATTERN (S M+) DEFINE M AS {reduction}(M.val) <= 14)
             ORDER BY k, first_seq"
        );
        ctx.sql(&format!("SET {setting} = false")).await?;
        let direct = plan(&ctx, &sql).await?;
        let display = datafusion::physical_plan::displayable(direct.as_ref())
            .indent(false)
            .to_string();
        assert!(
            display.contains("M: Incremental{vm:direct-expr}"),
            "{ty} {display}"
        );
        assert!(display.contains(":Registers["), "{ty} {display}");
        let input = matcher_input(&direct).unwrap();
        let schema = input.schema();
        let fields: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(fields, ["p", "seq", "val"], "{ty} {display}");
        ctx.sql(&format!("SET {setting} = true")).await?;
        let reference = plan(&ctx, &sql).await?;
        let reference_display =
            datafusion::physical_plan::displayable(reference.as_ref())
                .indent(false)
                .to_string();
        assert!(
            reference_display.contains(":Accumulator"),
            "{ty} {reference_display}"
        );
        let actual = collect(direct, ctx.task_ctx()).await?;
        let expected = collect(reference, ctx.task_ctx()).await?;
        assert!(!actual.is_empty(), "{ty}");
        assert_eq!(
            concat_batches(&expected[0].schema(), &expected)?,
            concat_batches(&actual[0].schema(), &actual)?,
            "{ty} {reduction}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn null_safe_physical_predicate_supplies_its_managed_slot_only_on_candidate_rows()
-> Result<()> {
    let ctx = context()?;
    // Multi-branch CASE stays on the Physical fallback path while remaining
    // null-safe on NULL rows; also verify IS NOT DISTINCT FROM takes DirectPredicateExpr.
    let readings = "WITH readings AS (SELECT p, seq, CASE WHEN seq = 3 THEN NULL ELSE v END AS v FROM ticks)";
    let physical_sql = format!(
        "{readings}
        SELECT p, seq, v FROM readings MATCH_RECOGNIZE (
          PARTITION BY p ORDER BY seq ALL ROWS PER MATCH PATTERN (A)
          DEFINE A AS CASE WHEN SUM(A.v) IS NULL THEN A.v IS NULL WHEN SUM(A.v) = CAST(A.v AS BIGINT) THEN true ELSE false END)
        ORDER BY p, seq"
    );
    let direct_sql = format!(
        "{readings}
        SELECT p, seq, v FROM readings MATCH_RECOGNIZE (
          PARTITION BY p ORDER BY seq ALL ROWS PER MATCH PATTERN (A)
          DEFINE A AS SUM(A.v) IS NOT DISTINCT FROM CAST(A.v AS BIGINT))
        ORDER BY p, seq"
    );
    let expected = ctx
        .sql(&format!(
            "{readings} SELECT p, seq, v FROM readings ORDER BY p, seq"
        ))
        .await?
        .collect()
        .await?;
    // ALL ROWS passthrough fields admit NULL for an empty match. Preserve
    // source names, types and metadata while comparing the independent rows.
    let source = expected[0].schema();
    let output = Arc::new(Schema::new_with_metadata(
        source
            .fields()
            .iter()
            .map(|f| f.as_ref().clone().with_nullable(true))
            .collect::<Vec<_>>(),
        source.metadata().clone(),
    ));
    let expected = concat_batches(&output, &expected)?;
    assert_eq!(
        expected.column(2).as_ref(),
        &Int32Array::from(vec![
            Some(10),
            Some(5),
            None,
            Some(7),
            Some(2),
            Some(3),
            None,
            Some(5),
        ])
    );
    for (sql, marker) in [
        (physical_sql.as_str(), "vm:fallback:"),
        (direct_sql.as_str(), "vm:direct-expr"),
    ] {
        for (disabled, backend) in [(false, ":Registers["), (true, ":Accumulator")] {
            ctx.sql(&format!("SET match_recognize.diagnostics.disable_register_aggregate_backend = {disabled}")).await?;
            let root = plan(&ctx, sql).await?;
            let display = datafusion::physical_plan::displayable(root.as_ref())
                .indent(false)
                .to_string();
            assert!(
                display.contains(marker) && display.contains(backend),
                "{display}"
            );
            let schema = matcher_input(&root).unwrap().schema();
            let fields: Vec<_> =
                schema.fields().iter().map(|f| f.name().as_str()).collect();
            assert_eq!(fields, ["p", "seq", "v"], "{display}");
            let actual = collect(root, ctx.task_ctx()).await?;
            assert_eq!(expected, concat_batches(&actual[0].schema(), &actual)?);
        }
    }
    Ok(())
}

#[tokio::test]
async fn offset_and_managed_predicates_share_a_raw_matcher_input() -> Result<()> {
    let ctx = context()?;
    let sql = "WITH intervals AS (
        SELECT seq * 5 AS lo, seq * 5 + v AS hi FROM ticks WHERE p = 1)
        SELECT start_at, end_at, n FROM intervals MATCH_RECOGNIZE (
          ORDER BY lo, hi MEASURES FIRST(lo) AS start_at, MAX(hi) AS end_at, COUNT(*) AS n
          ONE ROW PER MATCH PATTERN (A* B) DEFINE A AS NEXT(lo) <= MAX(hi))
        ORDER BY start_at";
    for (disabled, backend) in [(false, ":Registers["), (true, ":Accumulator")] {
        ctx.sql(&format!("SET match_recognize.diagnostics.disable_register_aggregate_backend = {disabled}")).await?;
        let root = plan(&ctx, sql).await?;
        let display = datafusion::physical_plan::displayable(root.as_ref())
            .indent(false)
            .to_string();
        assert!(
            display.contains("NEXT(lo, 1)") && display.contains(backend),
            "{display}"
        );
        let schema = matcher_input(&root).unwrap().schema();
        let fields: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(fields, ["lo", "hi"], "{display}");
        let actual = collect(root, ctx.task_ctx()).await?;
        let actual = concat_batches(&actual[0].schema(), &actual)?;
        assert_eq!(actual.num_rows(), 2);
        assert_eq!(actual.column(0).as_ref(), &Int64Array::from(vec![5, 20]));
        assert_eq!(actual.column(1).as_ref(), &Int64Array::from(vec![15, 27]));
        assert_eq!(actual.column(2).as_ref(), &Int64Array::from(vec![3, 1]));
    }
    Ok(())
}
