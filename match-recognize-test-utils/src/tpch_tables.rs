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

//! TPC-H table specifications and Trino schema names for tests.
//!
//! The test harness registers all eight standard TPC-H tables.

use datafusion::common::Result;

pub struct TestTpchTableSpec {
    pub name: &'static str,
    pub trino_projection: &'static str,
}

pub const TEST_TPCH_TABLE_SPECS: &[TestTpchTableSpec] = &[
    TestTpchTableSpec {
        name: "region",
        trino_projection: "regionkey AS r_regionkey, name AS r_name, comment AS r_comment",
    },
    TestTpchTableSpec {
        name: "nation",
        trino_projection: "nationkey AS n_nationkey, name AS n_name, regionkey AS n_regionkey, comment AS n_comment",
    },
    TestTpchTableSpec {
        name: "customer",
        trino_projection: "custkey AS c_custkey, name AS c_name, address AS c_address, nationkey AS c_nationkey, phone AS c_phone, acctbal AS c_acctbal, mktsegment AS c_mktsegment, comment AS c_comment",
    },
    TestTpchTableSpec {
        name: "supplier",
        trino_projection: "suppkey AS s_suppkey, name AS s_name, address AS s_address, nationkey AS s_nationkey, phone AS s_phone, acctbal AS s_acctbal, comment AS s_comment",
    },
    TestTpchTableSpec {
        name: "part",
        trino_projection: "partkey AS p_partkey, name AS p_name, mfgr AS p_mfgr, brand AS p_brand, type AS p_type, size AS p_size, container AS p_container, retailprice AS p_retailprice, comment AS p_comment",
    },
    TestTpchTableSpec {
        name: "partsupp",
        trino_projection: "partkey AS ps_partkey, suppkey AS ps_suppkey, availqty AS ps_availqty, supplycost AS ps_supplycost, comment AS ps_comment",
    },
    TestTpchTableSpec {
        name: "orders",
        trino_projection: "orderkey AS o_orderkey, custkey AS o_custkey, orderstatus AS o_orderstatus, totalprice AS o_totalprice, orderdate AS o_orderdate, orderpriority AS o_orderpriority, clerk AS o_clerk, shippriority AS o_shippriority, comment AS o_comment",
    },
    TestTpchTableSpec {
        name: "lineitem",
        trino_projection: "orderkey AS l_orderkey, partkey AS l_partkey, suppkey AS l_suppkey, linenumber AS l_linenumber, quantity AS l_quantity, extendedprice AS l_extendedprice, discount AS l_discount, tax AS l_tax, returnflag AS l_returnflag, linestatus AS l_linestatus, shipdate AS l_shipdate, commitdate AS l_commitdate, receiptdate AS l_receiptdate, shipinstruct AS l_shipinstruct, shipmode AS l_shipmode, comment AS l_comment",
    },
];

/// Resolve the Trino TPCH schema name for a scale factor.
///
/// The Trino TPCH connector exposes:
/// - `tpch.tiny` for the tiny dataset used by `0.01`
/// - `tpch.sfN` for integer scale factors such as `1.0` or `10.0`
/// - quoted schema names such as `tpch."sf0.1"` for other fractional scales
pub fn tpch_schema_name_for_scale(scale_factor: f64) -> Result<String> {
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
        return Err(datafusion::common::DataFusionError::Plan(format!(
            "scale factor must be positive and finite, got {scale_factor}"
        )));
    }

    // tiny aliases SF 0.01; smaller scales retain their requested size.
    if scale_factor == 0.01 {
        Ok("tpch.tiny".to_string())
    } else if scale_factor.fract() == 0.0 {
        Ok(format!("tpch.sf{scale_factor:.0}"))
    } else {
        Ok(format!("tpch.\"sf{scale_factor}\""))
    }
}

#[cfg(test)]
mod tests {
    use super::tpch_schema_name_for_scale;

    #[test]
    fn tpch_scale_schema_policy_has_literal_names() {
        for (scale, expected) in [
            (1.0, "tpch.sf1"),
            (10.0, "tpch.sf10"),
            (0.1, "tpch.\"sf0.1\""),
            (1.5, "tpch.\"sf1.5\""),
            (0.01, "tpch.tiny"),
            (0.005, "tpch.\"sf0.005\""),
        ] {
            assert_eq!(tpch_schema_name_for_scale(scale).unwrap(), expected);
        }
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                tpch_schema_name_for_scale(invalid)
                    .unwrap_err()
                    .to_string()
                    .contains("scale factor must be positive"),
                "{invalid}"
            );
        }
    }
}
