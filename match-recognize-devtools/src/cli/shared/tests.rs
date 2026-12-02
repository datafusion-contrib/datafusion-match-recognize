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

#[test]
fn test_strip_trailing_limit() {
    for sql in [
        "SELECT * FROM table LIMIT 100",
        "SELECT * FROM table LIMIT 100;",
        "SELECT * FROM table\nLIMIT 100  ",
        "SELECT * FROM table limit 500 ; ",
        "SELECT * FROM table LIMIT 20; -- sample",
        "SELECT * FROM table LIMIT /* preview */ 20 /* end */; -- sample\n",
        "SELECT * FROM table\r\nLIMIT 20;\r\n-- sample",
    ] {
        assert_eq!(strip_trailing_limit(sql), "SELECT * FROM table", "{sql}");
    }
    for sql in [
        "SELECT * FROM (SELECT * FROM table LIMIT 10) t",
        "SELECT limit_count FROM table",
        "SELECT 'LIMIT 20'",
        "SELECT 1 -- LIMIT 20",
        "SELECT 1 /* LIMIT 20 */",
        "SELECT 1 LIMIT 20 OFFSET 2",
        "SELECT 1 LIMIT 2.5",
        "SELECT 1 LIMIT 20; SELECT 2",
        "SELECT 'unterminated LIMIT 20",
        "SELECT 1 LIMIT 20 /* unterminated",
    ] {
        assert_eq!(strip_trailing_limit(sql), sql, "{sql}");
    }
    assert_eq!(
        strip_trailing_limit("SELECT 'é😀' AS value LIMIT 20; -- sample"),
        "SELECT 'é😀' AS value"
    );
    assert_eq!(
        strip_trailing_limit("SELECT 'é😀' AS value\nLIMIT 20; -- sample"),
        "SELECT 'é😀' AS value"
    );
}

#[test]
fn timeout_formatters_report_infinite_time_and_either_timed_out_ratio() {
    let time = format_time_or_timeout(f64::INFINITY);
    assert_eq!(console::strip_ansi_codes(&time), "TIMEOUT");
    for (left, right) in [(f64::INFINITY, 10.0), (10.0, f64::INFINITY)] {
        assert_eq!(format_ratio_or_timeout(left, right), "-");
    }
}

#[test]
fn ratio_formatter_guards_invalid_times_and_colors_baseline_speedups_green() {
    for (df_elapsed, other_elapsed) in [
        (0.0, 10.0),
        (10.0, 0.0),
        (0.0, 0.0),
        (-1.0, 10.0),
        (10.0, -1.0),
        (f64::NAN, 10.0),
        (10.0, f64::NAN),
        (f64::NEG_INFINITY, 10.0),
        (10.0, f64::NEG_INFINITY),
        (1e16, 10.0),
        (10.0, 1e16),
        (f64::MIN_POSITIVE, 1e14),
    ] {
        assert_eq!(
            format_ratio_or_timeout(df_elapsed, other_elapsed),
            "-",
            "({df_elapsed}, {other_elapsed})"
        );
    }

    assert_eq!(
        console::strip_ansi_codes(&format_ratio_or_timeout(10.0, 20.0)),
        "2.00x"
    );
    assert_eq!(format_ratio_or_timeout(10.0, 10.0), "1.00x");
    assert_eq!(
        console::strip_ansi_codes(&format_ratio_or_timeout(20.0, 10.0)),
        "0.50x"
    );

    let green = |text: &str| {
        console::Style::new()
            .green()
            .force_styling(true)
            .apply_to(text)
            .to_string()
    };
    let red = |text: &str| {
        console::Style::new()
            .red()
            .force_styling(true)
            .apply_to(text)
            .to_string()
    };
    assert_ne!(green("1.05x"), "1.05x");
    assert_ne!(red("0.95x"), "0.95x");

    for (df_elapsed, other_elapsed, expected) in [
        (10.0, 20.0, green("2.00x")),
        (100.0, 105.0, green("1.05x")),
        (100.0, 104.0, "1.04x".to_string()),
        (100.0, 100.0, "1.00x".to_string()),
        (100.0, 96.0, "0.96x".to_string()),
        (100.0, 95.0, red("0.95x")),
        (20.0, 10.0, red("0.50x")),
    ] {
        assert_eq!(
            super::format::format_ratio_or_timeout_styled(
                df_elapsed,
                other_elapsed,
                true
            ),
            expected,
            "({df_elapsed}, {other_elapsed})"
        );
    }
}

#[test]
fn timing_label_truncation_handles_zero_exact_short_and_unicode_widths() {
    for (name, width, expected) in [
        ("abcdef", 0, ""),
        ("abcdef", 1, "."),
        ("abcdef", 2, ".."),
        ("abcdef", 3, "..."),
        ("abcdef", 4, "a..."),
        ("abcdef", 6, "abcdef"),
        ("short", 10, "short"),
        ("a→bcdef", 5, "a→..."),
        ("é→😀", 3, "..."),
        ("é→😀", 4, "é→😀"),
        ("é😀xyz", 5, "é..."),
    ] {
        assert_eq!(
            format::truncate_timing_label(name, width),
            expected,
            "({name:?}, {width})"
        );
        assert_eq!(
            format_query_labels([name], width),
            [expected],
            "({name:?}, {width})"
        );
    }
}

#[test]
fn timing_labels_disambiguate_truncated_names_and_reserve_existing_labels() {
    let first = "customer_transactions_monthly_window_comparison_running.sql";
    let second = "customer_transactions_monthly_window_comparison_final.sql";
    for width in [38, 48] {
        let existing = format!("[1] {}", format::truncate_timing_label(first, width - 4));
        let labels = format_query_labels([first, "short.sql", second, &existing], width);

        assert_eq!(
            labels[0],
            format!("[2] {}", format::truncate_timing_label(first, width - 4))
        );
        assert_eq!(labels[1], "short.sql");
        assert_eq!(
            labels[2],
            format!("[3] {}", format::truncate_timing_label(second, width - 4))
        );
        assert_eq!(labels[3], existing);
        assert!(
            labels
                .iter()
                .all(|label| console::measure_text_width(label) <= width)
        );
    }
}

#[test]
fn test_format_query_output_header_plain() {
    let query = BenchmarkQuery {
        id: None,
        name: "Q1".to_string(),
        sql: "SELECT 1".to_string(),
        source: QuerySource::Inline {
            label: "inline-1".to_string(),
        },
        conditions: Vec::new(),
        suite: Default::default(),
        group: None,
        tier: Default::default(),
        diagnostic_target: None,
        diagnostic_control: None,
        presort: None,
        is_sql_test: false,
    };

    assert_eq!(
        format_query_output_header(&query, "DataFusion", "RUN", false),
        concat!(
            "\n================================================================================\n",
            "=== Q1 [DataFusion] (RUN) ===\n",
            "================================================================================\n\n",
            "-- Source: inline: inline-1\n-- SQL:\nSELECT 1\n\n-- RUN Output:\n"
        )
    );
}

#[test]
fn selected_slt_keeps_order_count_queries_and_independent_conditions() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("ordered.slt");
    std::fs::write(
        &path,
        concat!(
            "statement ok\nCREATE TABLE selected_setup (value INT);\n\n",
            "skipif trino\nquery I\nSELECT 1\n----\n1\n\n",
            "skipif trino\nstatement ok\nINSERT INTO selected_setup VALUES (2);\n\n",
            "query I\nSELECT COUNT(*) FROM selected_setup\n----\n1\n\n",
            "statement ok\nDROP TABLE selected_setup;\n"
        ),
    )
    .unwrap();
    let commands = super::queries::load_slt_commands(
        &path,
        directory.path(),
        QueryResolutionOptions::default(),
    )
    .unwrap();
    assert_eq!(
        super::queries::command_transcript(&commands, directory.path()),
        "\
statement ordered
  CREATE TABLE selected_setup (value INT);
query ordered#1 [file ordered.slt; test_case slt] [skipif trino]
  SELECT 1
statement ordered [skipif trino]
  INSERT INTO selected_setup VALUES (2);
query ordered#2 [file ordered.slt; test_case slt]
  SELECT COUNT(*) FROM selected_setup
statement ordered
  DROP TABLE selected_setup;"
    );
}

#[test]
fn query_resolution_preserves_inline_sql_and_reports_a_genuinely_missing_path() {
    let inputs = [
        "SELECT 6/2 AS ratio",
        "SELECT 'https://example.com' AS url",
        "SELECT/**/6/2",
        "/*query*/SELECT/2",
    ];
    let commands = resolve_queries_with_options(
        &Some(inputs.map(str::to_string).to_vec()),
        QueryResolutionOptions::default(),
    )
    .unwrap()
    .commands;
    assert_eq!(
        commands.iter().map(QueryCommand::sql).collect::<Vec<_>>(),
        inputs
    );
    assert!(commands.iter().all(QueryCommand::is_query));
    let directory = tempfile::tempdir().unwrap();
    let missing = directory.path().join("missing.sql");
    let error = resolve_queries_with_options(
        &Some(vec![missing.display().to_string()]),
        QueryResolutionOptions::default(),
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("Query file not found: {}", missing.display())
    );
}

#[tokio::test]
async fn query_output_rejects_input_aliases_for_run_and_explain() {
    use crate::cli::Cli;
    use clap::Parser;
    use std::fs;
    use std::path::Path;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let sql = root.join("input.sql");
    let wrapper = root.join("wrapper.slt");
    let nested = root.join("nested.slt.part");
    let leaf = root.join("leaf.slt.part");
    let setup = root.join("setup.slt.part");
    let inputs = [
        (&sql, "SELECT FROM;\n"),
        (&wrapper, "include nested.slt.part\n"),
        (&nested, "include setup.slt.part\ninclude leaf.slt.part\n"),
        (&leaf, "query I\nSELECT 17\n----\n17\n"),
        (&setup, "statement ok\nCREATE TABLE output_guard (v INT);\n"),
    ];
    for (input, contents) in inputs {
        fs::write(input, contents).unwrap();
    }

    let hard_link = root.join("hard-link.out");
    fs::hard_link(&leaf, &hard_link).unwrap();
    #[cfg(unix)]
    let symlink = {
        let path = root.join("symlink.out");
        std::os::unix::fs::symlink(&leaf, &path).unwrap();
        path
    };
    let run_text_alias = root.join("missing-run-text/../input.sql");
    let explain_alias = root.join("missing-explain/../input.sql");
    let cases: &[(&str, &str, &Path, &Path)] = &[
        ("explain", "--output", &sql, &sql),
        ("run", "--output", &sql, &run_text_alias),
        ("explain", "--output", &sql, &explain_alias),
        ("explain", "--output", &wrapper, &wrapper),
        ("run", "--output", &wrapper, &nested),
        ("run", "--output", &wrapper, &hard_link),
        #[cfg(unix)]
        ("explain", "--output", &wrapper, &symlink),
    ];

    for &(command, flag, query, output) in cases {
        let error = Cli::try_parse_from([
            "mt",
            command,
            "-q",
            query.to_str().unwrap(),
            flag,
            output.to_str().unwrap(),
        ])
        .unwrap()
        .run()
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("would overwrite query input"),
            "{command} {flag} {}: {error:#}",
            output.display()
        );
        for (input, contents) in inputs {
            assert_eq!(fs::read_to_string(input).unwrap(), contents);
        }
    }
}

#[tokio::test]
async fn query_output_rejects_derived_sql_owner() {
    use crate::cli::Cli;
    use clap::Parser;
    use std::fs;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("test_files");
    let owner = root.join("execution/synthetic/owner.slt");
    let derived = root.join("compatibility/execution/derived.slt");
    let wrapper = derived.with_file_name("wrapper.slt");
    let owner_sql = "# CASE_ID: EXS-PAT-001\nquery I\nSELECT 17\n----\n17\n";
    fs::create_dir_all(owner.parent().unwrap()).unwrap();
    fs::create_dir_all(derived.parent().unwrap()).unwrap();
    fs::write(&owner, owner_sql).unwrap();
    fs::write(
        &derived,
        concat!(
            "# CASE_ID: TRINO-PAT-001\n",
            "# QUERY_FROM_CASE: EXS-PAT-001\n",
            "# QUERY_FROM_FILE: execution/synthetic/owner.slt\n",
            "query I\n/* DERIVED_QUERY */ SELECT 1;\n----\n17\n",
        ),
    )
    .unwrap();
    fs::write(&wrapper, "include derived.slt\n").unwrap();

    for query in [&derived, &wrapper] {
        let error = Cli::try_parse_from([
            "mt",
            "run",
            "-q",
            query.to_str().unwrap(),
            "--output",
            owner.to_str().unwrap(),
        ])
        .unwrap()
        .run()
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("would overwrite query input"),
            "{}: {error:#}",
            query.display()
        );
        assert_eq!(fs::read_to_string(&owner).unwrap(), owner_sql);
    }
}

#[test]
fn query_output_accepts_new_and_distinct_existing_outputs() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("input.sql");
    let output = directory.path().join("output.txt");
    std::fs::write(&input, "SELECT 17").unwrap();
    let queries = resolve_queries_with_options(
        &Some(vec![input.display().to_string()]),
        QueryResolutionOptions::default(),
    )
    .unwrap();
    queries.validate_output_path(&output).unwrap();
    std::fs::write(&output, "previous run").unwrap();
    queries.validate_output_path(&output).unwrap();
}
