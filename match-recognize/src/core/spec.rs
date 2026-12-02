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

//! Generic source-level MATCH_RECOGNIZE specification.
//!
//! Source expressions use a generic type parameter. SQL and Substrait adapters
//! can therefore use the same specification without exposing their own syntax
//! tree types to this crate.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use crate::core::pattern::{AfterMatchSkip, Pattern, RowsPerMatch, Symbol};

/// Result type for source-level `MATCH_RECOGNIZE` specification validation.
pub type MatchRecognizeSpecResult<T> = Result<T, MatchRecognizeSpecError>;

/// Source-level `MATCH_RECOGNIZE` specification shared by importers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MatchRecognizeSpec<E> {
    /// PARTITION BY expressions.
    pub partition_by: Vec<E>,
    /// ORDER BY expressions and sort options.
    pub order_by: Vec<MatchRecognizeSortExpr<E>>,
    /// ONE ROW PER MATCH / ALL ROWS PER MATCH source output mode.
    pub source_rows_per_match: RowsPerMatch,
    /// AFTER MATCH SKIP behavior.
    pub after_match_skip: AfterMatchSkip,
    /// Source pattern AST.
    pub pattern: Pattern,
    /// Complete declared pattern-symbol domain in importer order.
    ///
    /// Planning canonicalizes case-insensitive names into deterministic order
    /// before assigning numeric identifiers.
    pub symbols: Vec<String>,
    /// DEFINE predicates keyed by symbol.
    pub definitions: Vec<MatchRecognizeDefinition<E>>,
    /// MEASURES expressions.
    pub measures: Vec<MatchRecognizeMeasure<E>>,
    /// How the consumer should build the output projection.
    pub output: MatchRecognizeOutputContract<E>,
}

impl<E> MatchRecognizeSpec<E> {
    /// Validate and return a source-level spec.
    pub fn try_new(self) -> MatchRecognizeSpecResult<Self> {
        self.validate()?;
        Ok(self)
    }

    /// Check the symbol and name rules for an unbound source specification.
    pub fn validate(&self) -> MatchRecognizeSpecResult<()> {
        let symbols = symbol_map(&self.symbols)?;
        validate_pattern_symbols(&self.pattern, &symbols)?;
        validate_definitions(&self.definitions, &symbols)?;
        validate_skip_target(&self.after_match_skip, &symbols)?;
        validate_measures(&self.measures)?;
        self.output.validate()?;
        Ok(())
    }
}

/// Source-level ORDER BY expression and sort options.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MatchRecognizeSortExpr<E> {
    /// Expression that produces the sort key.
    pub expr: E,
    /// Sort direction for this key.
    pub direction: MatchRecognizeSortDirection,
    /// Placement of null keys.
    pub null_ordering: MatchRecognizeNullOrdering,
}

/// Sort direction for a source-level ORDER BY expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatchRecognizeSortDirection {
    /// Ascending order.
    Asc,
    /// Descending order.
    Desc,
}

/// Null ordering for a source-level ORDER BY expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatchRecognizeNullOrdering {
    /// Nulls precede non-null values.
    First,
    /// Nulls follow non-null values.
    Last,
}

/// DEFINE predicate for a single pattern symbol.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MatchRecognizeDefinition<E> {
    /// Declared pattern-symbol name, matched case-insensitively.
    pub symbol: String,
    /// Boolean condition for rows assigned to `symbol`.
    pub predicate: E,
}

/// MEASURES expression.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MatchRecognizeMeasure<E> {
    /// Output name; validation rejects `None` in a completed specification.
    pub name: Option<String>,
    /// Expression evaluated for this measure.
    pub expression: E,
}

/// Describes the output of a source-level `MATCH_RECOGNIZE` specification.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MatchRecognizeOutputContract<E> {
    /// Output is derived by the consumer from source rows, metadata, measures,
    /// and source schema.
    Derived,
    /// Output is exactly the provided named expression list.
    ExplicitNamedExpressions(Vec<MatchRecognizeNamedExpression<E>>),
}

impl<E> MatchRecognizeOutputContract<E> {
    fn validate(&self) -> Result<(), MatchRecognizeSpecError> {
        match self {
            Self::Derived => Ok(()),
            Self::ExplicitNamedExpressions(expressions) => {
                let mut seen = BTreeSet::new();
                for expr in expressions {
                    let key = normalize_name(&expr.name);
                    if !seen.insert(key) {
                        return Err(MatchRecognizeSpecError::DuplicateOutputName {
                            name: expr.name.clone(),
                        });
                    }
                }
                Ok(())
            }
        }
    }
}

/// Named expression used when the output is listed explicitly.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MatchRecognizeNamedExpression<E> {
    /// Exact output field name.
    pub name: String,
    /// Expression that produces the field.
    pub expression: E,
}

/// Validation error for a source-level MATCH_RECOGNIZE specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MatchRecognizeSpecError {
    /// The declared symbol list contains the same case-insensitive name twice.
    DuplicateSymbol {
        /// Repeated spelling from the declared symbol list.
        symbol: String,
    },
    /// The pattern contains two spellings of one case-insensitive symbol name.
    DuplicatePatternSymbol {
        /// Conflicting spelling encountered in the pattern.
        symbol: String,
        /// First spelling encountered in the pattern.
        previous: String,
    },
    /// The declared symbol list and symbols referenced by the pattern differ.
    PatternSymbolsMismatch {
        /// Declared symbols not referenced by the pattern.
        missing_from_pattern: Vec<String>,
        /// Pattern symbols absent from the declared list.
        unknown_in_pattern: Vec<String>,
    },
    /// More than one `DEFINE` entry targets the same case-insensitive symbol.
    DuplicateDefinition {
        /// Repeated definition target.
        symbol: String,
    },
    /// A `DEFINE` entry targets a symbol outside the declared domain.
    UnknownDefinition {
        /// Unknown definition target.
        symbol: String,
    },
    /// `AFTER MATCH SKIP TO FIRST/LAST` targets an undeclared symbol.
    UnknownSkipTarget {
        /// Unknown skip target.
        symbol: String,
    },
    /// A completed measure has no output name.
    MissingMeasureName,
    /// Two measures use the same case-insensitive output name.
    DuplicateMeasureName {
        /// Repeated measure name.
        name: String,
    },
    /// Two explicitly listed outputs use the same case-insensitive name.
    DuplicateOutputName {
        /// Repeated output name.
        name: String,
    },
}

impl Display for MatchRecognizeSpecError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateSymbol { symbol } => {
                write!(f, "duplicate MATCH_RECOGNIZE symbol: {symbol}")
            }
            Self::DuplicatePatternSymbol { symbol, previous } => write!(
                f,
                "MATCH_RECOGNIZE pattern symbol {symbol} conflicts with symbol {previous} by case-insensitive name"
            ),
            Self::PatternSymbolsMismatch {
                missing_from_pattern,
                unknown_in_pattern,
            } => write!(
                f,
                "pattern symbols do not match declared symbols: missing_from_pattern={missing_from_pattern:?}, unknown_in_pattern={unknown_in_pattern:?}"
            ),
            Self::DuplicateDefinition { symbol } => {
                write!(f, "duplicate DEFINE entry for symbol: {symbol}")
            }
            Self::UnknownDefinition { symbol } => {
                write!(f, "DEFINE entry references unknown symbol: {symbol}")
            }
            Self::UnknownSkipTarget { symbol } => {
                write!(f, "AFTER MATCH SKIP references unknown symbol: {symbol}")
            }
            Self::MissingMeasureName => {
                write!(f, "MEASURES expression requires a name")
            }
            Self::DuplicateMeasureName { name } => {
                write!(f, "duplicate MEASURES name: {name}")
            }
            Self::DuplicateOutputName { name } => {
                write!(f, "duplicate explicit output name: {name}")
            }
        }
    }
}

impl Error for MatchRecognizeSpecError {}

fn symbol_map(symbols: &[String]) -> MatchRecognizeSpecResult<BTreeMap<String, String>> {
    let mut seen = BTreeMap::new();
    for symbol in symbols {
        let key = normalize_name(symbol);
        if seen.insert(key, symbol.clone()).is_some() {
            return Err(MatchRecognizeSpecError::DuplicateSymbol {
                symbol: symbol.clone(),
            });
        }
    }
    Ok(seen)
}

fn validate_pattern_symbols(
    pattern: &Pattern,
    symbols: &BTreeMap<String, String>,
) -> MatchRecognizeSpecResult<()> {
    let pattern_symbols = pattern_symbol_map(pattern)?;

    let missing_from_pattern = symbols
        .iter()
        .filter(|(key, _)| !pattern_symbols.contains_key(*key))
        .map(|(_, symbol)| symbol.clone())
        .collect::<Vec<_>>();

    let unknown_in_pattern = pattern_symbols
        .iter()
        .filter(|(key, _)| !symbols.contains_key(*key))
        .map(|(_, symbol)| symbol.clone())
        .collect::<Vec<_>>();

    if missing_from_pattern.is_empty() && unknown_in_pattern.is_empty() {
        Ok(())
    } else {
        Err(MatchRecognizeSpecError::PatternSymbolsMismatch {
            missing_from_pattern,
            unknown_in_pattern,
        })
    }
}

fn validate_definitions<E>(
    definitions: &[MatchRecognizeDefinition<E>],
    symbols: &BTreeMap<String, String>,
) -> MatchRecognizeSpecResult<()> {
    let mut seen = BTreeSet::new();
    for definition in definitions {
        let key = normalize_name(&definition.symbol);
        if !symbols.contains_key(&key) {
            return Err(MatchRecognizeSpecError::UnknownDefinition {
                symbol: definition.symbol.clone(),
            });
        }
        if !seen.insert(key) {
            return Err(MatchRecognizeSpecError::DuplicateDefinition {
                symbol: definition.symbol.clone(),
            });
        }
    }
    Ok(())
}

fn validate_skip_target(
    after_match_skip: &AfterMatchSkip,
    symbols: &BTreeMap<String, String>,
) -> MatchRecognizeSpecResult<()> {
    let target = match after_match_skip {
        AfterMatchSkip::ToFirst(symbol) | AfterMatchSkip::ToLast(symbol) => symbol,
        AfterMatchSkip::PastLastRow | AfterMatchSkip::ToNextRow => return Ok(()),
    };

    if symbols.contains_key(&normalize_name(target)) {
        Ok(())
    } else {
        Err(MatchRecognizeSpecError::UnknownSkipTarget {
            symbol: target.clone(),
        })
    }
}

fn validate_measures<E>(
    measures: &[MatchRecognizeMeasure<E>],
) -> MatchRecognizeSpecResult<()> {
    let mut seen = BTreeSet::new();
    for measure in measures {
        let Some(name) = &measure.name else {
            return Err(MatchRecognizeSpecError::MissingMeasureName);
        };

        let key = normalize_name(name);
        if !seen.insert(key) {
            return Err(MatchRecognizeSpecError::DuplicateMeasureName {
                name: name.clone(),
            });
        }
    }
    Ok(())
}

fn pattern_symbol_map(
    pattern: &Pattern,
) -> MatchRecognizeSpecResult<BTreeMap<String, String>> {
    let mut pending = vec![pattern];
    let mut symbols: BTreeMap<String, String> = BTreeMap::new();
    while let Some(node) = pending.pop() {
        let leaf_symbols = match node {
            Pattern::Symbol(symbol) | Pattern::Exclude(symbol) => {
                std::slice::from_ref(symbol)
            }
            Pattern::Permute(permuted) => permuted.as_slice(),
            Pattern::Concat(parts) | Pattern::Alternation(parts) => {
                pending.extend(parts.iter().rev());
                continue;
            }
            Pattern::Group(inner) | Pattern::Repetition(inner, _) => {
                pending.push(inner);
                continue;
            }
        };
        for symbol in leaf_symbols {
            if let Symbol::Named(name) = symbol {
                let key = normalize_name(name);
                if let Some(previous) = symbols.get(&key) {
                    if previous != name {
                        return Err(MatchRecognizeSpecError::DuplicatePatternSymbol {
                            symbol: name.clone(),
                            previous: previous.clone(),
                        });
                    }
                } else {
                    symbols.insert(key, name.clone());
                }
            }
        }
    }
    Ok(symbols)
}

fn normalize_name(name: &str) -> String {
    name.to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::pattern::{EmptyMatchesMode, RepetitionQuantifier};

    type TestSpec = MatchRecognizeSpec<&'static str>;

    fn valid_spec() -> TestSpec {
        MatchRecognizeSpec {
            partition_by: vec!["account_id"],
            order_by: vec![MatchRecognizeSortExpr {
                expr: "event_time",
                direction: MatchRecognizeSortDirection::Asc,
                null_ordering: MatchRecognizeNullOrdering::Last,
            }],
            source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            after_match_skip: AfterMatchSkip::ToLast("B".to_string()),
            pattern: Pattern::Concat(vec![
                Pattern::Repetition(
                    Box::new(Pattern::Symbol(Symbol::Named("A".to_string()))),
                    RepetitionQuantifier::OneOrMore,
                ),
                Pattern::Symbol(Symbol::Named("B".to_string())),
            ]),
            symbols: vec!["A".to_string(), "B".to_string()],
            definitions: vec![
                MatchRecognizeDefinition {
                    symbol: "A".to_string(),
                    predicate: "price > 0",
                },
                MatchRecognizeDefinition {
                    symbol: "B".to_string(),
                    predicate: "price < prev(price)",
                },
            ],
            measures: vec![MatchRecognizeMeasure {
                name: Some("last_price".to_string()),
                expression: "last(price)",
            }],
            output: MatchRecognizeOutputContract::Derived,
        }
    }

    #[test]
    fn validate_rejects_case_insensitive_duplicate_symbols() {
        let mut spec = valid_spec();
        spec.symbols = vec!["A".to_string(), "a".to_string()];

        assert_eq!(
            spec.validate(),
            Err(MatchRecognizeSpecError::DuplicateSymbol {
                symbol: "a".to_string()
            })
        );
    }

    #[test]
    fn validate_requires_pattern_symbols_to_match_declared_symbols() {
        let mut spec = valid_spec();
        spec.symbols = vec!["A".to_string(), "C".to_string()];

        assert_eq!(
            spec.validate(),
            Err(MatchRecognizeSpecError::PatternSymbolsMismatch {
                missing_from_pattern: vec!["C".to_string()],
                unknown_in_pattern: vec!["B".to_string()],
            })
        );
    }

    #[test]
    fn validate_allows_repeated_pattern_symbol_occurrences() {
        let mut spec = valid_spec();
        spec.pattern = Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Named("A".to_string())),
            Pattern::Symbol(Symbol::Named("B".to_string())),
            Pattern::Symbol(Symbol::Named("A".to_string())),
        ]);

        assert_eq!(spec.validate(), Ok(()));
    }

    #[test]
    fn validate_rejects_case_insensitive_pattern_symbol_conflicts() {
        let mut spec = valid_spec();
        spec.pattern = Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Named("a".to_string())),
            Pattern::Symbol(Symbol::Named("A".to_string())),
            Pattern::Symbol(Symbol::Named("B".to_string())),
        ]);

        assert_eq!(
            spec.validate(),
            Err(MatchRecognizeSpecError::DuplicatePatternSymbol {
                symbol: "A".to_string(),
                previous: "a".to_string(),
            })
        );
    }

    #[test]
    fn validate_rejects_duplicate_definitions() {
        let mut spec = valid_spec();
        spec.definitions.push(MatchRecognizeDefinition {
            symbol: "a".to_string(),
            predicate: "volume > 10",
        });

        assert_eq!(
            spec.validate(),
            Err(MatchRecognizeSpecError::DuplicateDefinition {
                symbol: "a".to_string()
            })
        );
    }

    #[test]
    fn validate_rejects_unknown_definition_symbol() {
        let mut spec = valid_spec();
        spec.definitions.push(MatchRecognizeDefinition {
            symbol: "C".to_string(),
            predicate: "volume > 10",
        });

        assert_eq!(
            spec.validate(),
            Err(MatchRecognizeSpecError::UnknownDefinition {
                symbol: "C".to_string()
            })
        );
    }

    #[test]
    fn validate_rejects_unknown_skip_target() {
        let mut spec = valid_spec();
        spec.after_match_skip = AfterMatchSkip::ToFirst("C".to_string());

        assert_eq!(
            spec.validate(),
            Err(MatchRecognizeSpecError::UnknownSkipTarget {
                symbol: "C".to_string()
            })
        );
    }

    #[test]
    fn validate_rejects_missing_measure_name_when_required() {
        let mut spec = valid_spec();
        spec.output = MatchRecognizeOutputContract::ExplicitNamedExpressions(vec![
            MatchRecognizeNamedExpression {
                name: "out_price".to_string(),
                expression: "last_price",
            },
        ]);
        spec.measures = vec![MatchRecognizeMeasure {
            name: None,
            expression: "last(price)",
        }];

        assert_eq!(
            spec.validate(),
            Err(MatchRecognizeSpecError::MissingMeasureName)
        );
    }

    #[test]
    fn specification_rejects_duplicate_measure_and_explicit_output_names() {
        let named = |name: &str, expression| MatchRecognizeNamedExpression {
            name: name.into(),
            expression,
        };
        for output in [
            MatchRecognizeOutputContract::Derived,
            MatchRecognizeOutputContract::ExplicitNamedExpressions(vec![named(
                "out_price",
                "last_price",
            )]),
        ] {
            let mut spec = valid_spec();
            spec.output = output;
            spec.measures = vec![
                MatchRecognizeMeasure {
                    name: Some("m".into()),
                    expression: "last(price)",
                },
                MatchRecognizeMeasure {
                    name: Some("M".into()),
                    expression: "first(price)",
                },
            ];
            assert_eq!(
                spec.validate(),
                Err(MatchRecognizeSpecError::DuplicateMeasureName { name: "M".into() })
            );
        }
        let mut spec = valid_spec();
        spec.output = MatchRecognizeOutputContract::ExplicitNamedExpressions(vec![
            named("out_price", "last_price"),
            named("OUT_PRICE", "first_price"),
        ]);
        assert_eq!(
            spec.validate(),
            Err(MatchRecognizeSpecError::DuplicateOutputName {
                name: "OUT_PRICE".into()
            })
        );
    }
}
