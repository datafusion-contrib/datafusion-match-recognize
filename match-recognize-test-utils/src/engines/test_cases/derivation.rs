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

//! Reuses SQL between test_case cases and validates the related metadata.

use std::collections::HashMap;
use std::fmt;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use datafusion::sql::sqlparser::ast::{TableFactor, Visit, Visitor};
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::parser::Parser;
use datafusion::sql::sqlparser::tokenizer::{Token, Tokenizer, Whitespace};

use super::{
    DERIVED_EXECUTION_QUERY_SQL, DERIVED_QUERY_SQL, DerivedQueryCorpusValidation,
    SqlTestCase, SqlTestCaseCommand, SqlTestCaseFile, SqlTestCommandHeader,
    SqlTestParseError, collect_test_files, is_derived_query_placeholder,
    parse_query_ownership_directive, parse_test_case_content, parse_test_case_file,
    query_header_expects_error, test_lines_outside_sql_and_results,
};

/// Resolve linked SQL by the one-based line of its authored command header.
///
/// The derived case still supplies its expected output and `QUERY_FROM_*`
/// metadata. Only the SQL text comes from the referenced case. Files without
/// derived-query metadata remain ordinary SQLLogicTest inputs and are not
/// subject to repository query-ownership policy.
pub(in crate::engines) fn derived_query_sql_by_line(
    path: &Path,
) -> Result<HashMap<usize, String>, SqlTestParseError> {
    let parsed = parse_test_case_file(path)?;
    derived_query_replacements(path, &parsed).map(|(sql, _)| sql)
}

impl SqlTestCaseFile {
    /// Resolve derived SQL together with the canonical files that supplied it.
    pub(in crate::engines) fn derived_query_sql_with_owners(
        &self,
        path: &Path,
    ) -> Result<(HashMap<usize, String>, Vec<PathBuf>), SqlTestParseError> {
        derived_query_replacements(path, self)
    }
}

fn derived_query_replacements(
    path: &Path,
    parsed: &SqlTestCaseFile,
) -> Result<(HashMap<usize, String>, Vec<PathBuf>), SqlTestParseError> {
    if !parsed
        .cases
        .iter()
        .any(|case| case.metadata.query_from_case.is_some())
    {
        return Ok((HashMap::new(), Vec::new()));
    }
    validate_test_query_ownership(path, parsed)?;

    let (test_root, derived_file) = find_test_root(path)?;
    let derivation = classify_query_derivation(&test_root, &derived_file)?;
    let mut owner_cache: HashMap<PathBuf, HashMap<String, SqlTestCase>> = HashMap::new();
    let mut replacements = HashMap::new();

    for case in &parsed.cases {
        let Some(owner_case_id) = case.metadata.query_from_case.as_deref() else {
            continue;
        };
        let placeholder = derivation.placeholder();
        let command = derived_placeholder_command(path, case, placeholder)?;

        let owner = resolve_query_owner_file(
            &test_root,
            &derivation,
            case.metadata.query_from_file.as_deref(),
        )?;
        let owner_cases = load_query_owner_cases(&owner.path, &mut owner_cache)?;
        let owner_case = owner_cases.get(owner_case_id).ok_or_else(|| {
            test_case_error(
                path,
                &case.case_id,
                format!(
                    "owner case '{owner_case_id}' not found in {}",
                    owner.path.display()
                ),
            )
        })?;
        if owner.path == derived_file && owner_case_id == case.case_id {
            return Err(test_case_error(
                path,
                &case.case_id,
                "a derived case cannot own its own query",
            ));
        }
        validate_case_query_ownership(&owner.path, owner_case)?;
        if owner_case.metadata.query_from_case.is_some() {
            return Err(test_case_error(
                path,
                &case.case_id,
                format!(
                    "owner case '{owner_case_id}' in {} is itself derived; derivation chains and cycles are not allowed",
                    owner.path.display()
                ),
            ));
        }
        if owner.authored_explain && owner_case.metadata.query_local_reason.is_none() {
            return Err(test_case_error(
                path,
                &case.case_id,
                format!(
                    "explain owner case '{owner_case_id}' in {} must be marked QUERY_LOCAL",
                    owner.path.display()
                ),
            ));
        }
        let owner_command = owned_command(&owner.path, owner_case)?;
        // The zero-based SQL body starts immediately after the command header,
        // so `sql_range.start` is the one-based line of the command header.
        replacements.insert(
            command.sql_range.start,
            materialized_query_sql(
                &derivation,
                owner.authored_explain,
                &owner_command.sql,
                &command.header,
            )?,
        );
    }

    Ok((replacements, owner_cache.into_keys().collect()))
}

/// Verify that completion preserved each derived case's owner and authored SQL.
pub(in crate::engines) fn validate_completed_derived_queries(
    path: &Path,
    completed: &str,
) -> Result<(), SqlTestParseError> {
    let authored = parse_test_case_file(path)?;
    let parsed = parse_test_case_content(path, completed)?;
    validate_test_query_ownership(path, &parsed)?;
    let authored_cases = authored
        .cases
        .iter()
        .filter(|case| case.metadata.query_from_case.is_some())
        .collect::<Vec<_>>();
    let completed_cases = parsed
        .cases
        .iter()
        .filter(|case| case.metadata.query_from_case.is_some())
        .collect::<Vec<_>>();
    if authored_cases.len() != completed_cases.len() {
        return Err(SqlTestParseError::new(format!(
            "{}: completion changed the number of derived cases",
            path.display()
        )));
    }
    for (authored, completed) in authored_cases.into_iter().zip(completed_cases) {
        if authored.case_id != completed.case_id
            || authored.metadata.query_from_case != completed.metadata.query_from_case
            || authored.metadata.query_from_file != completed.metadata.query_from_file
        {
            return Err(test_case_error(
                path,
                &authored.case_id,
                "completion changed the derived case or its query owner",
            ));
        }
        // Headers and expectations may change, but all SQL bodies must survive.
        let commands_preserved = authored.commands.len() == completed.commands.len()
            && authored
                .commands
                .iter()
                .zip(&completed.commands)
                .all(|(before, after)| before.sql.trim() == after.sql.trim());
        if !commands_preserved {
            return Err(test_case_error(
                path,
                &authored.case_id,
                "completion changed the commands in the derived case",
            ));
        }
    }
    Ok(())
}

/// Check the links used to reuse SQL between `.slt` cases.
///
/// This read-only check builds linked cases in memory. It reports missing
/// source cases, paths outside the test_case directory, link chains, cycles, and
/// invalid placeholders without rewriting any file. It also rejects duplicate
/// `MATCH_RECOGNIZE` SQL within one sharing group; duplicate cases should use
/// `QUERY_FROM_CASE` instead.
pub fn validate_derived_query_corpus(
    test_root: &Path,
) -> Result<DerivedQueryCorpusValidation, SqlTestParseError> {
    let test_root = test_root.canonicalize().map_err(|error| {
        SqlTestParseError::new(format!(
            "Failed to canonicalize test_case root '{}': {error}",
            test_root.display()
        ))
    })?;
    if test_root
        .file_name()
        .is_none_or(|name| name != "test_files")
    {
        return Err(SqlTestParseError::new(format!(
            "Derived-query corpus root must be a test_files directory: {}",
            test_root.display()
        )));
    }

    let mut files = Vec::new();
    collect_test_files(&test_root, &[".slt", ".slt.part"], &mut files)?;
    files.sort();

    let mut validation = DerivedQueryCorpusValidation {
        test_files: files.len(),
        ..Default::default()
    };
    let mut authored_match_queries = HashMap::new();
    for path in files {
        let parsed = parse_test_case_file(&path)?;
        validate_test_query_ownership(&path, &parsed)?;
        for case in &parsed.cases {
            if case.metadata.query_from_case.is_some() {
                validation.derived_cases += 1;
            }
        }
        if let Some(domain) = query_ownership_domain(&test_root, &path) {
            validate_unique_authored_match_queries(
                &domain,
                &path,
                &parsed,
                &mut authored_match_queries,
            )?;
        }
        derived_query_replacements(&path, &parsed)?;
    }
    Ok(validation)
}

fn query_ownership_domain(test_root: &Path, path: &Path) -> Option<PathBuf> {
    let relative = path.strip_prefix(test_root).ok()?;
    if relative.starts_with("benchmarks/core")
        || relative.starts_with("benchmarks/diagnostics")
    {
        return Some(PathBuf::from("compatibility/execution"));
    }
    for compatibility_root in [
        Path::new("compatibility/execution"),
        Path::new("compatibility/explain"),
    ] {
        if relative.starts_with(compatibility_root) {
            return Some(compatibility_root.to_path_buf());
        }
    }

    for local_root in [Path::new("execution"), Path::new("explain")] {
        if let Ok(suffix) = relative.strip_prefix(local_root) {
            let dataset = suffix.components().next()?;
            return Some(local_root.join(dataset.as_os_str()));
        }
    }
    None
}

fn validate_unique_authored_match_queries(
    domain: &Path,
    path: &Path,
    parsed: &SqlTestCaseFile,
    authored_match_queries: &mut HashMap<(PathBuf, String), (PathBuf, String)>,
) -> Result<(), SqlTestParseError> {
    for case in &parsed.cases {
        if case.metadata.query_from_case.is_some() {
            continue;
        }
        for command in &case.commands {
            if !command_has_match_recognize(command) {
                continue;
            }

            let key = (domain.to_path_buf(), command.sql.trim().to_string());
            if let Some((owner_path, owner_case_id)) = authored_match_queries.get(&key) {
                return Err(test_case_error(
                    path,
                    &case.case_id,
                    format!(
                        "duplicates authored MATCH_RECOGNIZE SQL from {} [{}] in ownership domain '{}'; keep one owner and use QUERY_FROM_CASE with QUERY_FROM_FILE",
                        owner_path.display(),
                        owner_case_id,
                        domain.display(),
                    ),
                ));
            }
            authored_match_queries
                .insert(key, (path.to_path_buf(), case.case_id.clone()));
        }
    }
    Ok(())
}

fn validate_test_query_ownership(
    path: &Path,
    parsed: &SqlTestCaseFile,
) -> Result<(), SqlTestParseError> {
    let authored_directives =
        test_lines_outside_sql_and_results(parsed.lines.iter().map(String::as_str))
            .try_fold(0usize, |count, (_, line, _)| {
                Ok::<_, SqlTestParseError>(
                    count + usize::from(parse_query_ownership_directive(line)?.is_some()),
                )
            })?;
    let case_directives = parsed
        .cases
        .iter()
        .map(|case| {
            usize::from(case.metadata.query_from_case.is_some())
                + usize::from(case.metadata.query_from_file.is_some())
                + usize::from(case.metadata.query_local_reason.is_some())
        })
        .sum::<usize>();
    if authored_directives != case_directives {
        return Err(SqlTestParseError::new(format!(
            "{}: query-ownership metadata must belong to one CASE_ID header",
            path.display()
        )));
    }
    for command in &parsed.unowned_commands {
        if command_is_semantic(command) {
            let message = if is_derived_query_placeholder(&command.sql) {
                "derived query placeholder requires a CASE_ID with QUERY_FROM_CASE"
            } else {
                "authored MATCH_RECOGNIZE command requires its own stable CASE_ID"
            };
            return Err(SqlTestParseError::new(format!(
                "{}:{}: {message}",
                path.display(),
                command.header_line + 1,
            )));
        }
    }
    for case in &parsed.cases {
        validate_case_query_ownership(path, case)?;
    }
    Ok(())
}

fn validate_case_query_ownership(
    path: &Path,
    case: &SqlTestCase,
) -> Result<(), SqlTestParseError> {
    if case.metadata.query_from_case.is_some()
        && case.metadata.query_local_reason.is_some()
    {
        return Err(test_case_error(
            path,
            &case.case_id,
            "QUERY_FROM_CASE and QUERY_LOCAL are mutually exclusive",
        ));
    }
    if case.metadata.query_from_case.is_none() && case.metadata.query_from_file.is_some()
    {
        return Err(test_case_error(
            path,
            &case.case_id,
            "QUERY_FROM_FILE is valid only with QUERY_FROM_CASE",
        ));
    }
    let semantic_commands = case
        .commands
        .iter()
        .filter(|command| command_is_semantic(command))
        .collect::<Vec<_>>();
    if case.metadata.query_from_case.is_none()
        && let Some(command) = semantic_commands
            .iter()
            .find(|command| is_derived_query_placeholder(&command.sql))
    {
        return Err(test_case_error(
            path,
            &case.case_id,
            format!(
                "derived query placeholder at line {} requires QUERY_FROM_CASE",
                command.header_line + 1,
            ),
        ));
    }
    if semantic_commands.len() > 1 {
        let later = semantic_commands[1];
        return Err(test_case_error(
            path,
            &case.case_id,
            format!(
                "authored MATCH_RECOGNIZE command at line {} requires its own stable CASE_ID; one CASE_ID may own only one semantic command",
                later.header_line + 1,
            ),
        ));
    }
    Ok(())
}

fn command_has_match_recognize(command: &SqlTestCaseCommand) -> bool {
    let mut tokens = Vec::new();
    // Error test_cases can contain malformed SQL after the MATCH_RECOGNIZE clause starts.
    // Keep the tokens collected before a tokenizer error.
    let _ = Tokenizer::new(&GenericDialect, &command.sql)
        .tokenize_with_location_into_buf(&mut tokens);
    let mut significant = tokens
        .iter()
        .map(|token| &token.token)
        .filter(|token| !matches!(token, Token::Whitespace(_)))
        .peekable();
    while let Some(token) = significant.next() {
        if matches!(token, Token::Word(word) if word.keyword == Keyword::MATCH_RECOGNIZE)
            && matches!(significant.peek(), Some(Token::LParen))
        {
            struct FindMatchRecognize;
            impl Visitor for FindMatchRecognize {
                type Break = ();

                fn pre_visit_table_factor(
                    &mut self,
                    factor: &TableFactor,
                ) -> ControlFlow<Self::Break> {
                    if matches!(factor, TableFactor::MatchRecognize { .. }) {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                }
            }

            // The token match still identifies malformed clause test cases.
            return Parser::parse_sql(&GenericDialect, &command.sql)
                .map_or(true, |statements| {
                    statements.visit(&mut FindMatchRecognize).is_break()
                });
        }
    }
    false
}

fn command_is_semantic(command: &SqlTestCaseCommand) -> bool {
    is_derived_query_placeholder(&command.sql) || command_has_match_recognize(command)
}

fn derived_placeholder_command<'a>(
    path: &Path,
    case: &'a SqlTestCase,
    placeholder: &str,
) -> Result<&'a SqlTestCaseCommand, SqlTestParseError> {
    let mut commands = case
        .commands
        .iter()
        .filter(|command| command.sql.trim() == placeholder);
    match (commands.next(), commands.next()) {
        (Some(command), None) => Ok(command),
        (None, None) => Err(test_case_error(
            path,
            &case.case_id,
            format!("derived query body must be the shared placeholder '{placeholder}'",),
        )),
        _ => Err(test_case_error(
            path,
            &case.case_id,
            "QUERY_FROM_CASE must identify exactly one derived command",
        )),
    }
}

fn owned_command<'a>(
    path: &Path,
    case: &'a SqlTestCase,
) -> Result<&'a SqlTestCaseCommand, SqlTestParseError> {
    match case
        .commands
        .iter()
        .find(|command| command_has_match_recognize(command))
    {
        Some(command) => Ok(command),
        None if case.commands.len() == 1 => Ok(&case.commands[0]),
        None => Err(test_case_error(
            path,
            &case.case_id,
            "query owner must identify exactly one command",
        )),
    }
}

fn test_case_error(
    path: &Path,
    case_id: &str,
    message: impl fmt::Display,
) -> SqlTestParseError {
    SqlTestParseError::new(format!("{} [{case_id}]: {message}", path.display()))
}

fn find_test_root(path: &Path) -> Result<(PathBuf, PathBuf), SqlTestParseError> {
    let absolute = path.canonicalize().map_err(|error| {
        SqlTestParseError::new(format!(
            "Failed to canonicalize test_case '{}': {error}",
            path.display()
        ))
    })?;
    let test_root = absolute
        .ancestors()
        .find(|ancestor| {
            ancestor
                .file_name()
                .is_some_and(|name| name == "test_files")
        })
        .map(Path::to_path_buf)
        .ok_or_else(|| {
            SqlTestParseError::new(format!(
                "TestHarness '{}' is not under a test_files root",
                path.display()
            ))
        })?;
    Ok((test_root, absolute))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum QueryDerivation {
    Explain {
        expected_execution_owner_root: PathBuf,
        additional_query_owner_root: Option<PathBuf>,
        expected_explain_owner_root: PathBuf,
        default_owner: PathBuf,
    },
    Execution,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedQueryOwner {
    path: PathBuf,
    authored_explain: bool,
}

impl QueryDerivation {
    fn placeholder(&self) -> &'static str {
        match self {
            Self::Explain { .. } => DERIVED_QUERY_SQL,
            Self::Execution => DERIVED_EXECUTION_QUERY_SQL,
        }
    }
}

fn classify_query_derivation(
    test_root: &Path,
    derived_file: &Path,
) -> Result<QueryDerivation, SqlTestParseError> {
    let relative = derived_file.strip_prefix(test_root).map_err(|_| {
        SqlTestParseError::new(format!(
            "Derived test file '{}' is outside '{}'",
            derived_file.display(),
            test_root.display()
        ))
    })?;
    if derived_file.extension().and_then(|value| value.to_str()) != Some("slt") {
        return Err(SqlTestParseError::new(format!(
            "QUERY_FROM_CASE is supported only in .slt test_cases: {}",
            derived_file.display()
        )));
    }

    if let Ok(suffix) = relative.strip_prefix("explain") {
        let dataset = suffix.components().next().ok_or_else(|| {
            SqlTestParseError::new(format!(
                "Explain test_case must belong to a dataset directory: {}",
                derived_file.display()
            ))
        })?;
        return Ok(QueryDerivation::Explain {
            expected_execution_owner_root: test_root.join("execution"),
            additional_query_owner_root: None,
            expected_explain_owner_root: test_root
                .join("explain")
                .join(dataset.as_os_str()),
            default_owner: test_root.join("execution").join(suffix),
        });
    }
    if let Ok(suffix) = relative.strip_prefix("compatibility/explain") {
        return Ok(QueryDerivation::Explain {
            expected_execution_owner_root: test_root.join("compatibility/execution"),
            additional_query_owner_root: Some(test_root.join("benchmarks")),
            expected_explain_owner_root: test_root.join("compatibility/explain"),
            default_owner: test_root.join("compatibility/execution").join(suffix),
        });
    }
    if relative.starts_with("execution")
        || relative.starts_with("compatibility/execution")
    {
        return Ok(QueryDerivation::Execution);
    }

    Err(SqlTestParseError::new(format!(
        "QUERY_FROM_CASE is supported only in execution or explain .slt test_cases: {}",
        derived_file.display()
    )))
}

fn resolve_query_owner_file(
    test_root: &Path,
    derivation: &QueryDerivation,
    override_path: Option<&Path>,
) -> Result<ResolvedQueryOwner, SqlTestParseError> {
    let owner = match derivation {
        QueryDerivation::Explain { default_owner, .. } => override_path
            .map(|path| test_root.join(path))
            .unwrap_or_else(|| default_owner.clone()),
        QueryDerivation::Execution => {
            let override_path = override_path.ok_or_else(|| {
                SqlTestParseError::new(
                    "QUERY_FROM_FILE is required for non-explain QUERY_FROM_CASE",
                )
            })?;
            test_root.join(override_path)
        }
    };
    let owner = normalize_test_path(&owner);
    if !owner.starts_with(test_root) {
        return Err(SqlTestParseError::new(format!(
            "QUERY_FROM_FILE must resolve under test_files root '{}', got '{}'",
            test_root.display(),
            owner.display()
        )));
    }
    if !owner.is_file() {
        return Err(SqlTestParseError::new(format!(
            "Owner test_case does not exist: {}",
            owner.display()
        )));
    }
    let owner = owner.canonicalize().map_err(|error| {
        SqlTestParseError::new(format!(
            "Failed to canonicalize owner test_case '{}': {error}",
            owner.display()
        ))
    })?;
    if !owner.starts_with(test_root) {
        return Err(SqlTestParseError::new(format!(
            "QUERY_FROM_FILE must resolve under test_files root '{}', got '{}'",
            test_root.display(),
            owner.display()
        )));
    }
    let authored_explain = match derivation {
        QueryDerivation::Execution => false,
        QueryDerivation::Explain {
            expected_execution_owner_root,
            ..
        } if owner.starts_with(expected_execution_owner_root) => false,
        QueryDerivation::Explain {
            additional_query_owner_root: Some(additional_query_owner_root),
            ..
        } if owner.starts_with(additional_query_owner_root) => false,
        QueryDerivation::Explain {
            expected_explain_owner_root,
            ..
        } if override_path.is_some()
            && owner.starts_with(expected_explain_owner_root) =>
        {
            true
        }
        QueryDerivation::Explain {
            expected_execution_owner_root,
            additional_query_owner_root,
            expected_explain_owner_root,
            ..
        } => {
            let additional = additional_query_owner_root
                .as_ref()
                .map(|root| format!(", additional query-owner root '{}'", root.display()))
                .unwrap_or_default();
            return Err(SqlTestParseError::new(format!(
                "QUERY_FROM_FILE must resolve under '{}'{additional} or sibling explain root '{}', got '{}'",
                expected_execution_owner_root.display(),
                expected_explain_owner_root.display(),
                owner.display()
            )));
        }
    };
    Ok(ResolvedQueryOwner {
        path: owner,
        authored_explain,
    })
}

fn normalize_test_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn load_query_owner_cases<'a>(
    path: &Path,
    cache: &'a mut HashMap<PathBuf, HashMap<String, SqlTestCase>>,
) -> Result<&'a HashMap<String, SqlTestCase>, SqlTestParseError> {
    if !cache.contains_key(path) {
        let parsed = parse_test_case_file(path)?;
        let mut cases = HashMap::new();
        for case in parsed.cases {
            let case_id = case.case_id.clone();
            if cases.insert(case_id.clone(), case).is_some() {
                return Err(SqlTestParseError::new(format!(
                    "Duplicate CASE_ID '{case_id}' in owner test_case {}",
                    path.display()
                )));
            }
        }
        cache.insert(path.to_path_buf(), cases);
    }
    Ok(cache.get(path).expect("owner cache was inserted"))
}

fn materialized_query_sql(
    derivation: &QueryDerivation,
    authored_explain: bool,
    owner_sql: &str,
    header: &SqlTestCommandHeader,
) -> Result<String, SqlTestParseError> {
    match derivation {
        QueryDerivation::Explain { .. } => {
            derived_explain_sql(owner_sql, header, authored_explain)
        }
        QueryDerivation::Execution => Ok(derived_execution_sql(owner_sql, header)),
    }
}

fn sql_statement_terminator(sql: &str) -> &'static str {
    let mut tokens = Vec::new();
    if Tokenizer::new(&GenericDialect, sql)
        .tokenize_with_location_into_buf(&mut tokens)
        .is_err()
    {
        return if sql.ends_with(';') { "" } else { ";" };
    }
    let last_significant = tokens
        .iter()
        .rev()
        .map(|token| &token.token)
        .find(|token| !matches!(token, Token::Whitespace(_)));
    if matches!(last_significant, Some(Token::SemiColon)) {
        return "";
    }
    match tokens.last().map(|token| &token.token) {
        Some(Token::Whitespace(Whitespace::SingleLineComment { .. })) => "\n;",
        _ => ";",
    }
}

fn derived_execution_sql(owner_sql: &str, header: &SqlTestCommandHeader) -> String {
    let owner_sql = owner_sql.trim();
    let requires_semicolon = match header {
        SqlTestCommandHeader::Query { result_types } => {
            query_header_expects_error(result_types)
        }
        SqlTestCommandHeader::Statement { .. } => true,
    };
    if requires_semicolon {
        let terminator = sql_statement_terminator(owner_sql);
        format!("{owner_sql}{terminator}")
    } else {
        owner_sql.to_string()
    }
}

fn derived_explain_sql(
    owner_sql: &str,
    header: &SqlTestCommandHeader,
    authored_explain: bool,
) -> Result<String, SqlTestParseError> {
    let owner_sql = owner_sql.trim();
    let prefix = if authored_explain {
        let mut tokens = Vec::new();
        // Keep the tokens preceding a tokenizer error for the authored EXPLAIN check.
        let _ = Tokenizer::new(&GenericDialect, owner_sql)
            .tokenize_with_location_into_buf(&mut tokens);
        let mut significant = tokens
            .iter()
            .map(|token| &token.token)
            .filter(|token| !matches!(token, Token::Whitespace(_)));
        if !matches!(
            significant.next(),
            Some(Token::Word(word))
                if word.quote_style.is_none() && word.value.eq_ignore_ascii_case("EXPLAIN")
        ) {
            return Err(SqlTestParseError::new(
                "an explain-local query owner must contain authored EXPLAIN SQL",
            ));
        }
        ""
    } else {
        "EXPLAIN "
    };
    match header {
        SqlTestCommandHeader::Query { result_types }
            if has_textual_result_types(result_types) =>
        {
            Ok(format!("{prefix}{owner_sql}"))
        }
        SqlTestCommandHeader::Statement { ok: true, .. } => {
            let terminator = sql_statement_terminator(owner_sql);
            Ok(format!("{prefix}{owner_sql}{terminator}"))
        }
        _ => Err(SqlTestParseError::new(
            "QUERY_FROM_CASE requires a textual query or statement ok block",
        )),
    }
}

fn has_textual_result_types(header_tail: &str) -> bool {
    // Sort mode and label follow the column-type token in a query header.
    header_tail
        .split_whitespace()
        .next()
        .is_some_and(|types| types.bytes().all(|kind| matches!(kind, b'T' | b't')))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{
        SqlTestCommandHeader, derived_execution_sql, derived_explain_sql,
        parse_test_case_content, query_header_expects_error,
    };

    #[test]
    fn execution_statement_preserves_trailing_comments() {
        let statement_ok = SqlTestCommandHeader::Statement {
            ok: true,
            header: "statement ok".into(),
        };
        let query_error = SqlTestCommandHeader::Query {
            result_types: "error some failure".into(),
        };
        let query_ok = SqlTestCommandHeader::Query {
            result_types: "I".into(),
        };
        for (owner, header, header_line, expected) in [
            (
                "SELECT 1 -- note",
                &statement_ok,
                "statement ok",
                "SELECT 1 -- note\n;",
            ),
            (
                "SELECT 1; -- note",
                &statement_ok,
                "statement ok",
                "SELECT 1; -- note",
            ),
            (
                "SELECT 1 /* note */",
                &statement_ok,
                "statement ok",
                "SELECT 1 /* note */;",
            ),
            (
                "SELECT 1; /* note */",
                &statement_ok,
                "statement ok",
                "SELECT 1; /* note */",
            ),
            (
                "SELECT 1 -- note",
                &query_error,
                "query error some failure",
                "SELECT 1 -- note\n;",
            ),
            (
                "SELECT 1; -- note",
                &query_error,
                "query error some failure",
                "SELECT 1; -- note",
            ),
            ("SELECT 1 -- note", &query_ok, "query I", "SELECT 1 -- note"),
        ] {
            let sql = derived_execution_sql(owner, header);
            assert_eq!(sql, expected);
            let block = match header {
                SqlTestCommandHeader::Query { result_types }
                    if !query_header_expects_error(result_types) =>
                {
                    format!("{header_line}\n{sql}\n----\n1\n")
                }
                _ => format!("{header_line}\n{sql}\n"),
            };
            let parsed =
                parse_test_case_content(Path::new("execution.slt"), &block).unwrap();
            let [command] = parsed.unowned_commands.as_slice() else {
                panic!("expected one command");
            };
            assert_eq!(command.header, *header);
            assert_eq!(command.sql, sql);
        }
    }

    #[test]
    fn explain_statement_preserves_trailing_comments() {
        let header = SqlTestCommandHeader::Statement {
            ok: true,
            header: "statement ok".into(),
        };
        for (owner, authored, expected) in [
            ("SELECT 1 -- note", false, "EXPLAIN SELECT 1 -- note\n;"),
            ("SELECT 1; -- note", false, "EXPLAIN SELECT 1; -- note"),
            (
                "EXPLAIN SELECT 1; -- note",
                true,
                "EXPLAIN SELECT 1; -- note",
            ),
        ] {
            let sql = derived_explain_sql(owner, &header, authored).unwrap();
            assert_eq!(sql, expected);
            let parsed = parse_test_case_content(
                Path::new("explain.slt"),
                &format!("statement ok\n{sql}\n"),
            )
            .unwrap();
            let [command] = parsed.unowned_commands.as_slice() else {
                panic!("expected one statement");
            };
            assert_eq!(command.header, header);
            assert_eq!(command.sql, sql);
        }
    }

    #[test]
    fn authored_explain_uses_the_first_significant_token() {
        let header = SqlTestCommandHeader::Query {
            result_types: "TT".into(),
        };
        for sql in [
            "EXPLAIN/* comment */ SELECT 1",
            "-- comment\nEXPLAIN SELECT 1",
            "explain SELECT 1",
        ] {
            assert_eq!(derived_explain_sql(sql, &header, true).unwrap(), sql);
        }
        for sql in ["-- EXPLAIN\nSELECT 1", "\"EXPLAIN\" SELECT 1"] {
            let error = derived_explain_sql(sql, &header, true).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("must contain authored EXPLAIN SQL")
            );
        }
    }
}
