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

//! Descriptive engine profiles for the CLI.

use std::collections::HashSet;
use std::fmt;

use anyhow::{Result, bail};
use match_recognize_test_utils::engines::DataFusionEngineFlag;
pub use match_recognize_test_utils::engines::DataFusionEngineFlags as EngineFlags;

const PROFILE_NAMES: [&str; 3] = ["default", "sequential", "accumulator-backend"];

/// Core engine type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoreEngine {
    DataFusion,
    Substrait,
    Trino,
    DuckDb,
}

impl fmt::Display for CoreEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DataFusion => write!(f, "datafusion"),
            Self::Substrait => write!(f, "substrait"),
            Self::Trino => write!(f, "trino"),
            Self::DuckDb => write!(f, "duckdb"),
        }
    }
}

/// One resolved engine configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineSpec {
    pub core: CoreEngine,
    pub flags: EngineFlags,
    pub name: Option<String>,
}

impl EngineSpec {
    pub fn datafusion() -> Self {
        Self::datafusion_with_flags(EngineFlags::default())
    }

    pub fn trino() -> Self {
        Self {
            core: CoreEngine::Trino,
            flags: EngineFlags::default(),
            name: None,
        }
    }

    pub fn duckdb() -> Self {
        Self {
            core: CoreEngine::DuckDb,
            flags: EngineFlags::default(),
            name: None,
        }
    }

    pub fn substrait() -> Self {
        Self {
            core: CoreEngine::Substrait,
            flags: EngineFlags::default(),
            name: None,
        }
    }

    fn datafusion_with_flags(flags: EngineFlags) -> Self {
        Self {
            core: CoreEngine::DataFusion,
            flags,
            name: None,
        }
    }

    fn preset(name: &str) -> Option<Self> {
        let flags = match name {
            "default" => EngineFlags::default(),
            "sequential" => EngineFlags::from_flags([DataFusionEngineFlag::NoPar]),
            "accumulator-backend" => {
                EngineFlags::from_flags([DataFusionEngineFlag::NoVmAgg])
            }
            _ => return None,
        };
        Some(Self::datafusion_with_flags(flags))
    }

    /// Parse one descriptive profile selector.
    ///
    /// Supported inputs are a named preset, `trino`, `duckdb`, `substrait`, one
    /// descriptive mechanism name, or `datafusion:<mechanism>[,<mechanism>]`.
    /// A trailing `@label` supplies a display label. `df` is shorthand for
    /// `datafusion`.
    pub fn parse(selector: &str) -> Result<Self> {
        let selector = selector.trim();
        if selector.is_empty() {
            bail!("empty engine profile");
        }

        let (selector, label) = split_label(selector)?;
        let mut spec = if let Some(spec) = Self::preset(selector) {
            spec
        } else {
            match selector {
                "datafusion" | "df" => Self::datafusion(),
                "substrait" => Self::substrait(),
                "trino" => Self::trino(),
                "duckdb" => Self::duckdb(),
                _ if selector.starts_with("datafusion:") => {
                    let names = selector.strip_prefix("datafusion:").unwrap_or_default();
                    Self::datafusion_with_flags(parse_flag_list(names)?)
                }
                _ => {
                    let flag = parse_flag(selector)?;
                    Self::datafusion_with_flags(EngineFlags::from_flags([flag]))
                }
            }
        };

        spec.name = label;
        Ok(spec)
    }

    /// Resolve repeated profile selectors in their natural argument order.
    pub fn resolve_profiles(selectors: &[String]) -> Result<Vec<Self>> {
        let specs = selectors
            .iter()
            .map(|selector| Self::parse(selector))
            .collect::<Result<Vec<_>>>()?;

        let specs = Self::deduplicate(specs);
        Self::validate_unique_display_names(&specs)?;
        Ok(specs)
    }

    pub fn display_name(&self) -> String {
        if let Some(name) = &self.name {
            return name.clone();
        }

        match self.core {
            CoreEngine::Trino => "Trino".to_string(),
            CoreEngine::DuckDb => "DuckDB".to_string(),
            CoreEngine::Substrait => "Substrait round-trip".to_string(),
            CoreEngine::DataFusion => match self.profile_name() {
                Some("default") => "DataFusion".to_string(),
                Some(profile) => format!("DataFusion ({})", display_words(profile)),
                None => format!("DataFusion ({})", self.flags.to_sorted_vec().join(", ")),
            },
        }
    }

    /// Normalized selector suitable for reproduction commands.
    pub fn to_profile_selector(&self) -> String {
        let selector = match self.core {
            CoreEngine::Trino => "trino".to_string(),
            CoreEngine::DuckDb => "duckdb".to_string(),
            CoreEngine::Substrait => "substrait".to_string(),
            CoreEngine::DataFusion => self.profile_name().map_or_else(
                || format!("datafusion:{}", self.flags.to_sorted_vec().join(",")),
                str::to_string,
            ),
        };
        match &self.name {
            Some(name) => format!("{selector}@{name}"),
            None => selector,
        }
    }

    pub fn requires_trino(&self) -> bool {
        self.core == CoreEngine::Trino
    }

    pub fn default_engines() -> Vec<Self> {
        vec![Self::datafusion()]
    }

    fn profile_name(&self) -> Option<&'static str> {
        if self.core != CoreEngine::DataFusion {
            return None;
        }
        PROFILE_NAMES.iter().copied().find(|name| {
            Self::preset(name).is_some_and(|preset| preset.flags == self.flags)
        })
    }

    fn canonical_key(&self) -> (CoreEngine, Vec<&'static str>, String) {
        (self.core, self.flags.to_sorted_vec(), self.display_name())
    }

    fn deduplicate(specs: Vec<Self>) -> Vec<Self> {
        let mut seen = HashSet::new();
        specs
            .into_iter()
            .filter(|spec| seen.insert(spec.canonical_key()))
            .collect()
    }

    pub fn validate_unique_display_names(specs: &[Self]) -> Result<()> {
        let mut seen = HashSet::new();
        for spec in specs {
            let name = spec.display_name();
            if !seen.insert(name.clone()) {
                bail!(
                    "duplicate engine display name '{name}'; use unique '@label' suffixes"
                );
            }
        }
        Ok(())
    }
}

impl fmt::Display for EngineSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_profile_selector())
    }
}

/// Long help for the repeatable engine-profile selector, generated from the
/// same flag registry used by the parser.
pub fn engine_profile_help() -> String {
    let mut help = String::from(
        "Repeatable engine profile. Named profiles:\n\
         default              standard DataFusion configuration\n\
         sequential           request no-partition sequential fallback\n\
         substrait             DataFusion through Substrait round-trip\n\
         trino                 Trino reference engine\n\
         duckdb                native DuckDB engine\n\n\
         Individual DataFusion mechanisms:\n",
    );
    for flag in DataFusionEngineFlag::ALL.into_iter() {
        help.push_str(&format!("  {:34} {}\n", flag.name(), flag.description()));
    }
    help.push_str(
        "\nCombine mechanisms as datafusion:<name>,<name>. Add @label for a custom result label.",
    );
    help
}

fn parse_flag_list(list: &str) -> Result<EngineFlags> {
    let mut flags = HashSet::new();
    for name in list
        .split([',', '+'])
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        let flag = parse_flag(name)?;
        if !flags.insert(flag) {
            bail!("duplicate mechanism '{}' in engine profile", flag.name());
        }
    }
    if flags.is_empty() {
        bail!("DataFusion profile must name at least one mechanism");
    }
    Ok(EngineFlags::from_flags(flags))
}

fn parse_flag(value: &str) -> Result<DataFusionEngineFlag> {
    DataFusionEngineFlag::from_name(value).ok_or_else(|| {
        let valid = DataFusionEngineFlag::ALL
            .into_iter()
            .map(DataFusionEngineFlag::name)
            .collect::<Vec<_>>()
            .join(", ");
        anyhow::anyhow!("unknown engine profile '{value}'. Valid profiles and mechanisms: {}, {valid}, substrait, trino, duckdb", PROFILE_NAMES.join(", "))
    })
}

fn split_label(selector: &str) -> Result<(&str, Option<String>)> {
    let Some((selector, label)) = selector.rsplit_once('@') else {
        return Ok((selector, None));
    };
    validate_label(label)?;
    Ok((selector, Some(label.to_string())))
}

fn validate_label(label: &str) -> Result<()> {
    if label.is_empty() {
        bail!("empty custom label after '@'");
    }
    if !label.chars().all(|character| {
        character.is_alphanumeric() || character == '_' || character == '-'
    }) || !label.chars().next().is_some_and(char::is_alphabetic)
    {
        bail!(
            "invalid custom label '{label}': use a leading letter followed by letters, digits, underscores, or hyphens"
        );
    }
    Ok(())
}

fn display_words(profile: &str) -> String {
    profile.replace('-', " ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selectors(values: &[&str]) -> Vec<String> {
        values.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn named_profiles_resolve_core_flags_labels_and_runtime_requirements() {
        for (name, core, flags, label, trino) in [
            (
                "default",
                CoreEngine::DataFusion,
                vec![],
                "DataFusion",
                false,
            ),
            ("df", CoreEngine::DataFusion, vec![], "DataFusion", false),
            (
                "datafusion",
                CoreEngine::DataFusion,
                vec![],
                "DataFusion",
                false,
            ),
            (
                "sequential",
                CoreEngine::DataFusion,
                vec!["sequential"],
                "DataFusion (sequential)",
                false,
            ),
            (
                "accumulator-backend",
                CoreEngine::DataFusion,
                vec!["accumulator-backend"],
                "DataFusion (accumulator backend)",
                false,
            ),
            (
                "substrait",
                CoreEngine::Substrait,
                vec![],
                "Substrait round-trip",
                false,
            ),
            ("trino", CoreEngine::Trino, vec![], "Trino", true),
            ("duckdb", CoreEngine::DuckDb, vec![], "DuckDB", false),
        ] {
            let spec = EngineSpec::parse(name).unwrap();
            assert_eq!(
                (
                    spec.core,
                    spec.flags.to_sorted_vec(),
                    spec.display_name(),
                    spec.requires_trino()
                ),
                (core, flags, label.to_string(), trino),
                "{name}"
            );
        }
    }

    #[test]
    fn invalid_selectors_reject_obsolete_profiles_and_malformed_lists() {
        for selector in [
            "no-optimizations",
            "all-fallbacks",
            "halo",
            "physical-halo",
            "sorted-input",
            "sorted",
            "df.sorted",
            "df.no-cpath.no-popt:old",
            "df:old",
            "trino:reference",
            "matrix:without-compact-paths,without-pattern-optimizer",
            "matrix:df.no-cpath.no-popt",
            "matrix:,+",
            "matrix:sequential,sequential",
            "datafusion:no-cpath",
            "datafusion:sorted-input",
            "datafusion:,+",
            "datafusion:sequential+sequential",
            "substrait:sorted-input",
        ] {
            assert!(
                EngineSpec::resolve_profiles(&selectors(&[selector])).is_err(),
                "{selector}"
            );
        }
    }

    #[test]
    fn descriptive_mechanisms_normalize_noncanonical_order_and_separators() {
        let spec=EngineSpec::parse("datafusion:without-statistics-pruning+without-compact-paths,without-pattern-optimizer@comparison").unwrap();
        assert_eq!(
            spec.flags.to_sorted_vec(),
            [
                "without-compact-paths",
                "without-pattern-optimizer",
                "without-statistics-pruning"
            ]
        );
        assert_eq!(spec.display_name(), "comparison");
        assert_eq!(
            spec.to_profile_selector(),
            "datafusion:without-compact-paths,without-pattern-optimizer,without-statistics-pruning@comparison"
        );
        assert_eq!(
            EngineSpec::parse(&spec.to_profile_selector()).unwrap(),
            spec
        );
    }

    #[test]
    fn repeatable_profiles_preserve_order_and_deduplicate() {
        let resolved = EngineSpec::resolve_profiles(&selectors(&[
            "trino",
            "duckdb@native",
            "default",
            "sequential",
            "default",
            "duckdb@native",
        ]))
        .unwrap();
        let names: Vec<_> = resolved.iter().map(EngineSpec::display_name).collect();
        assert_eq!(
            names,
            vec!["Trino", "native", "DataFusion", "DataFusion (sequential)"]
        );
        assert_eq!(resolved[1].to_profile_selector(), "duckdb@native");
        assert_eq!(
            EngineSpec::parse(&resolved[1].to_profile_selector()).unwrap(),
            resolved[1]
        );
    }

    #[test]
    fn labels_must_be_unique() {
        let error =
            EngineSpec::resolve_profiles(&selectors(&["default@same", "trino@same"]))
                .unwrap_err();
        assert!(error.to_string().contains("duplicate engine display name"));
    }

    #[test]
    fn composed_flags_convert_to_nested_runtime_diagnostics() {
        let spec = EngineSpec::parse(
            "datafusion:without-compact-paths,without-pattern-optimizer,without-statistics-pruning,sequential",
        )
        .unwrap();
        let config = spec.flags.to_mr_config();
        assert!(config.diagnostics.disable_compact_paths);
        assert!(config.diagnostics.disable_pattern_optimizer);
        assert!(config.diagnostics.disable_statistics_absence_pruning);
        assert!(config.diagnostics.disable_parallel_no_partition);
    }
}
