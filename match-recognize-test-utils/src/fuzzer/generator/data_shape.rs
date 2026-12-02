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

//! TPC-derived table profiles and typed column selection.

use super::*;

///
/// The types mirror `match-recognize-test-utils/src/tpchgen.rs`. In particular,
/// `l_quantity` is a Decimal128 column, so it is intentionally excluded from
/// exact-integer aggregate generation.
const LINEITEM_COLUMNS: &[Column] = &[
    Column {
        name: "l_orderkey",
        kind: ColumnKind::ExactInteger,
    },
    Column {
        name: "l_partkey",
        kind: ColumnKind::ExactInteger,
    },
    Column {
        name: "l_suppkey",
        kind: ColumnKind::ExactInteger,
    },
    Column {
        name: "l_linenumber",
        kind: ColumnKind::ExactInteger,
    },
    Column {
        name: "l_quantity",
        kind: ColumnKind::Decimal,
    },
    Column {
        name: "l_extendedprice",
        kind: ColumnKind::Decimal,
    },
    Column {
        name: "l_discount",
        kind: ColumnKind::Decimal,
    },
    Column {
        name: "l_tax",
        kind: ColumnKind::Decimal,
    },
    Column {
        name: "l_shipdate",
        kind: ColumnKind::Date,
    },
    Column {
        name: "l_commitdate",
        kind: ColumnKind::Date,
    },
    Column {
        name: "l_receiptdate",
        kind: ColumnKind::Date,
    },
    Column {
        name: "l_returnflag",
        kind: ColumnKind::Text,
    },
    Column {
        name: "l_linestatus",
        kind: ColumnKind::Text,
    },
    Column {
        name: "l_shipinstruct",
        kind: ColumnKind::Text,
    },
    Column {
        name: "l_shipmode",
        kind: ColumnKind::Text,
    },
];

const STORE_SALES_COLUMNS: &[Column] = &[
    exact_integer_column("ss_sold_date_sk"),
    exact_integer_column("ss_sold_time_sk"),
    exact_integer_column("ss_item_sk"),
    exact_integer_column("ss_customer_sk"),
    exact_integer_column("ss_store_sk"),
    exact_integer_column("ss_promo_sk"),
    exact_integer_column("ss_ticket_number"),
    exact_integer_column("ss_quantity"),
    decimal_column("ss_sales_price"),
    decimal_column("ss_net_paid"),
    decimal_column("ss_net_profit"),
];

const CATALOG_SALES_COLUMNS: &[Column] = &[
    exact_integer_column("cs_sold_date_sk"),
    exact_integer_column("cs_sold_time_sk"),
    exact_integer_column("cs_item_sk"),
    exact_integer_column("cs_bill_customer_sk"),
    exact_integer_column("cs_ship_customer_sk"),
    exact_integer_column("cs_catalog_page_sk"),
    exact_integer_column("cs_order_number"),
    exact_integer_column("cs_quantity"),
    decimal_column("cs_sales_price"),
    decimal_column("cs_net_paid"),
    decimal_column("cs_net_profit"),
];

const WEB_SALES_COLUMNS: &[Column] = &[
    exact_integer_column("ws_sold_date_sk"),
    exact_integer_column("ws_sold_time_sk"),
    exact_integer_column("ws_item_sk"),
    exact_integer_column("ws_bill_customer_sk"),
    exact_integer_column("ws_web_page_sk"),
    exact_integer_column("ws_web_site_sk"),
    exact_integer_column("ws_order_number"),
    exact_integer_column("ws_quantity"),
    decimal_column("ws_sales_price"),
    decimal_column("ws_net_paid"),
    decimal_column("ws_net_profit"),
];

const STORE_RETURNS_COLUMNS: &[Column] = &[
    exact_integer_column("sr_returned_date_sk"),
    exact_integer_column("sr_return_time_sk"),
    exact_integer_column("sr_item_sk"),
    exact_integer_column("sr_customer_sk"),
    exact_integer_column("sr_store_sk"),
    exact_integer_column("sr_reason_sk"),
    exact_integer_column("sr_ticket_number"),
    exact_integer_column("sr_return_quantity"),
    decimal_column("sr_return_amt"),
    decimal_column("sr_net_loss"),
];

const CATALOG_RETURNS_COLUMNS: &[Column] = &[
    exact_integer_column("cr_returned_date_sk"),
    exact_integer_column("cr_returned_time_sk"),
    exact_integer_column("cr_item_sk"),
    exact_integer_column("cr_refunded_customer_sk"),
    exact_integer_column("cr_returning_customer_sk"),
    exact_integer_column("cr_catalog_page_sk"),
    exact_integer_column("cr_order_number"),
    exact_integer_column("cr_return_quantity"),
    decimal_column("cr_return_amount"),
    decimal_column("cr_net_loss"),
];

const WEB_RETURNS_COLUMNS: &[Column] = &[
    exact_integer_column("wr_returned_date_sk"),
    exact_integer_column("wr_returned_time_sk"),
    exact_integer_column("wr_item_sk"),
    exact_integer_column("wr_refunded_customer_sk"),
    exact_integer_column("wr_returning_customer_sk"),
    exact_integer_column("wr_web_page_sk"),
    exact_integer_column("wr_order_number"),
    exact_integer_column("wr_return_quantity"),
    decimal_column("wr_return_amt"),
    decimal_column("wr_net_loss"),
];

const TPCH_TABLE_PROFILES: &[TableProfile] = &[TableProfile {
    name: "lineitem",
    columns: LINEITEM_COLUMNS,
    order_columns: ["l_orderkey", "l_linenumber"],
    partition_columns: &["l_orderkey", "l_returnflag", "l_linestatus"],
    optional_output_column: Some("l_returnflag"),
}];

const TPCDS_TABLE_PROFILES: &[TableProfile] = &[
    TableProfile {
        name: "store_sales",
        columns: STORE_SALES_COLUMNS,
        order_columns: ["ss_ticket_number", "ss_item_sk"],
        partition_columns: &["ss_sold_date_sk", "ss_store_sk", "ss_customer_sk"],
        optional_output_column: Some("ss_quantity"),
    },
    TableProfile {
        name: "catalog_sales",
        columns: CATALOG_SALES_COLUMNS,
        order_columns: ["cs_order_number", "cs_item_sk"],
        partition_columns: &[
            "cs_sold_date_sk",
            "cs_catalog_page_sk",
            "cs_bill_customer_sk",
        ],
        optional_output_column: Some("cs_quantity"),
    },
    TableProfile {
        name: "web_sales",
        columns: WEB_SALES_COLUMNS,
        order_columns: ["ws_order_number", "ws_item_sk"],
        partition_columns: &["ws_sold_date_sk", "ws_web_site_sk", "ws_bill_customer_sk"],
        optional_output_column: Some("ws_quantity"),
    },
    TableProfile {
        name: "store_returns",
        columns: STORE_RETURNS_COLUMNS,
        order_columns: ["sr_ticket_number", "sr_item_sk"],
        partition_columns: &["sr_returned_date_sk", "sr_store_sk", "sr_customer_sk"],
        optional_output_column: Some("sr_return_quantity"),
    },
    TableProfile {
        name: "catalog_returns",
        columns: CATALOG_RETURNS_COLUMNS,
        order_columns: ["cr_order_number", "cr_item_sk"],
        partition_columns: &[
            "cr_returned_date_sk",
            "cr_catalog_page_sk",
            "cr_refunded_customer_sk",
        ],
        optional_output_column: Some("cr_return_quantity"),
    },
    TableProfile {
        name: "web_returns",
        columns: WEB_RETURNS_COLUMNS,
        order_columns: ["wr_order_number", "wr_item_sk"],
        partition_columns: &["wr_returned_date_sk", "wr_web_page_sk"],
        optional_output_column: Some("wr_return_quantity"),
    },
];

const fn exact_integer_column(name: &'static str) -> Column {
    Column {
        name,
        kind: ColumnKind::ExactInteger,
    }
}

const fn decimal_column(name: &'static str) -> Column {
    Column {
        name,
        kind: ColumnKind::Decimal,
    }
}

impl QueryGenerator {
    pub(super) fn select_table_profile(&mut self) {
        let profiles = table_profiles(self.dataset);
        let idx = self.rng.random_range(0..profiles.len());
        self.table_profile = &profiles[idx];
    }

    pub(super) fn pick_partition_column(&mut self) -> &'static str {
        let columns = self.table_profile.partition_columns;
        columns[self.rng.random_range(0..columns.len())]
    }

    pub(super) fn pick_non_order_partition_column(&mut self) -> &'static str {
        let order_columns = self.table_profile.order_columns;
        let candidates = self
            .table_profile
            .partition_columns
            .iter()
            .copied()
            .filter(|column| !order_columns.contains(column))
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            self.pick_partition_column()
        } else {
            candidates[self.rng.random_range(0..candidates.len())]
        }
    }

    pub(super) fn pick_partition_column_except(
        &mut self,
        excluded: &'static str,
    ) -> &'static str {
        let order_columns = self.table_profile.order_columns;
        let candidates = self
            .table_profile
            .partition_columns
            .iter()
            .copied()
            .filter(|column| *column != excluded && !order_columns.contains(column))
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            excluded
        } else {
            candidates[self.rng.random_range(0..candidates.len())]
        }
    }

    pub(super) fn pick_extra_order_column(&mut self) -> &'static str {
        let order_columns = self.table_profile.order_columns;
        let candidates = self
            .table_profile
            .columns
            .iter()
            .filter(|column| !order_columns.contains(&column.name))
            .map(|column| column.name)
            .collect::<Vec<_>>();
        candidates[self.rng.random_range(0..candidates.len())]
    }

    pub(super) fn pick_exact_integer_column(&mut self) -> &'static Column {
        self.pick_column(ColumnKind::ExactInteger)
    }

    pub(super) fn pick_decimal_column(&mut self) -> &'static Column {
        self.pick_column(ColumnKind::Decimal)
    }

    pub(super) fn pick_date_column(&mut self) -> &'static Column {
        self.pick_column(ColumnKind::Date)
    }

    pub(super) fn pick_text_column(&mut self) -> &'static Column {
        self.pick_column(ColumnKind::Text)
    }

    pub(super) fn pick_column(&mut self, kind: ColumnKind) -> &'static Column {
        let columns = self
            .table_profile
            .columns
            .iter()
            .filter(|column| column.kind == kind)
            .collect::<Vec<_>>();
        columns[self.rng.random_range(0..columns.len())]
    }

    pub(super) fn has_column_kind(&self, kind: ColumnKind) -> bool {
        self.table_profile
            .columns
            .iter()
            .any(|column| column.kind == kind)
    }

    pub(super) fn contains_column_kind_reference(
        &self,
        exprs: &str,
        kind: ColumnKind,
    ) -> bool {
        self.table_profile
            .columns
            .iter()
            .filter(|column| column.kind == kind)
            .any(|column| exprs.contains(column.name))
    }

    pub(super) fn pick_date_literal(&mut self) -> &'static str {
        const DATES: &[&str] = &[
            "1992-01-01",
            "1993-06-01",
            "1994-01-01",
            "1995-01-01",
            "1996-01-01",
        ];
        DATES[self.rng.random_range(0..DATES.len())]
    }
}

pub(super) fn table_profiles(dataset: TpcDataset) -> &'static [TableProfile] {
    match dataset {
        TpcDataset::Tpch => TPCH_TABLE_PROFILES,
        TpcDataset::Tpcds => TPCDS_TABLE_PROFILES,
    }
}

pub(super) fn default_table_profile(dataset: TpcDataset) -> &'static TableProfile {
    &table_profiles(dataset)[0]
}

pub(super) fn normal_input_limit_for_seed(seed: u64, profile: FuzzProfile) -> u32 {
    if matches!(profile, FuzzProfile::PathHistoryHeavy) {
        return PATH_HISTORY_INPUT_LIMIT;
    }

    if matches!(profile, FuzzProfile::BoundaryHeavy) {
        return NORMAL_BOUNDARY_INPUT_LIMITS
            [(seed as usize) % NORMAL_BOUNDARY_INPUT_LIMITS.len()];
    }

    match seed % 16 {
        0 => NORMAL_BOUNDARY_INPUT_LIMITS[2],
        5 => NORMAL_BOUNDARY_INPUT_LIMITS[1],
        10 => NORMAL_BOUNDARY_INPUT_LIMITS[0],
        _ => NORMAL_INPUT_LIMIT,
    }
}
