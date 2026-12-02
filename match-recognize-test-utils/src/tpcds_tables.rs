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

//! TPC-DS-derived table schemas and DataFusion registration helpers.
//!
//! These canonical schemas let SQL test_cases run against either DataFusion
//! Parquet or Trino memory tables without rewriting table references.
//! Identifier columns use Int64 at every supported scale. Trino memory-table
//! setup widens connector identifiers and aliases its `p_response_targe` column
//! to `p_response_target` to match this canonical schema.

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::{DataFusionError, Result};

// Match the upper bound in the pinned tpcdsgen scaling configuration.
const MAX_TPCDS_SCALE: f64 = 100_000.0;

pub(crate) fn validate_tpcds_scale(scale_factor: f64) -> Result<()> {
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
        return Err(DataFusionError::Plan(format!(
            "scale factor must be positive and finite, got {scale_factor}"
        )));
    }
    if scale_factor > MAX_TPCDS_SCALE {
        return Err(DataFusionError::Plan(format!(
            "TPC-DS scale factor must be at most {MAX_TPCDS_SCALE}, got {scale_factor}"
        )));
    }
    if scale_factor != 0.01 && scale_factor.fract() != 0.0 {
        return Err(DataFusionError::Plan(format!(
            "TPC-DS scale factor {scale_factor} is not supported; use 0.01 or a positive integer"
        )));
    }
    Ok(())
}

/// Resolve the Trino TPC-DS schema name for a scale factor.
///
/// Trino documents `tiny` for scale factor 0.01 and named integer schemas such
/// as `sf1`, `sf10`, and `sf100`. Scale factors must be 0.01 or a positive
/// integer up to 100,000 (the pinned TPC-DS generator's limit).
pub fn tpcds_schema_name_for_scale(scale_factor: f64) -> Result<String> {
    validate_tpcds_scale(scale_factor)?;
    Ok(if scale_factor == 0.01 {
        "tpcds.tiny".to_string()
    } else {
        format!("tpcds.sf{scale_factor:.0}")
    })
}

macro_rules! tpcds_tables {
    ($($name:literal => [$($field:expr),+ $(,)?]),+ $(,)?) => {
        /// TPC-DS-derived table names generated and registered by the test harness.
        pub const TPCDS_TABLE_NAMES: &[&str] = &[$($name),+];

        /// Return the Arrow schema used when reading generated TPC-DS `.dat` files.
        pub fn get_tpcds_table_schema(table: &str) -> Schema {
            match table {
                $($name => Schema::new(vec![$($field),+]),)+
                _ => panic!("unknown TPC-DS table: {table}"),
            }
        }
    };
}

tpcds_tables! {
    "call_center" => [
        identifier_field("cc_call_center_sk", false),
        Field::new("cc_call_center_id", DataType::Utf8, false),
        Field::new("cc_rec_start_date", DataType::Date32, true),
        Field::new("cc_rec_end_date", DataType::Date32, true),
        identifier_field("cc_closed_date_sk", true),
        identifier_field("cc_open_date_sk", true),
        Field::new("cc_name", DataType::Utf8, true),
        Field::new("cc_class", DataType::Utf8, true),
        Field::new("cc_employees", DataType::Int32, true),
        Field::new("cc_sq_ft", DataType::Int32, true),
        Field::new("cc_hours", DataType::Utf8, true),
        Field::new("cc_manager", DataType::Utf8, true),
        Field::new("cc_mkt_id", DataType::Int32, true),
        Field::new("cc_mkt_class", DataType::Utf8, true),
        Field::new("cc_mkt_desc", DataType::Utf8, true),
        Field::new("cc_market_manager", DataType::Utf8, true),
        Field::new("cc_division", DataType::Int32, true),
        Field::new("cc_division_name", DataType::Utf8, true),
        Field::new("cc_company", DataType::Int32, true),
        Field::new("cc_company_name", DataType::Utf8, true),
        Field::new("cc_street_number", DataType::Utf8, true),
        Field::new("cc_street_name", DataType::Utf8, true),
        Field::new("cc_street_type", DataType::Utf8, true),
        Field::new("cc_suite_number", DataType::Utf8, true),
        Field::new("cc_city", DataType::Utf8, true),
        Field::new("cc_county", DataType::Utf8, true),
        Field::new("cc_state", DataType::Utf8, true),
        Field::new("cc_zip", DataType::Utf8, true),
        Field::new("cc_country", DataType::Utf8, true),
        Field::new("cc_gmt_offset", DataType::Decimal128(5, 2), true),
        Field::new("cc_tax_percentage", DataType::Decimal128(5, 2), true),
    ],
    "catalog_page" => [
        identifier_field("cp_catalog_page_sk", false),
        Field::new("cp_catalog_page_id", DataType::Utf8, false),
        identifier_field("cp_start_date_sk", true),
        identifier_field("cp_end_date_sk", true),
        Field::new("cp_department", DataType::Utf8, true),
        Field::new("cp_catalog_number", DataType::Int32, true),
        Field::new("cp_catalog_page_number", DataType::Int32, true),
        Field::new("cp_description", DataType::Utf8, true),
        Field::new("cp_type", DataType::Utf8, true),
    ],
    "catalog_sales" => [
        identifier_field("cs_sold_date_sk", true),
        identifier_field("cs_sold_time_sk", true),
        identifier_field("cs_ship_date_sk", true),
        identifier_field("cs_bill_customer_sk", true),
        identifier_field("cs_bill_cdemo_sk", true),
        identifier_field("cs_bill_hdemo_sk", true),
        identifier_field("cs_bill_addr_sk", true),
        identifier_field("cs_ship_customer_sk", true),
        identifier_field("cs_ship_cdemo_sk", true),
        identifier_field("cs_ship_hdemo_sk", true),
        identifier_field("cs_ship_addr_sk", true),
        identifier_field("cs_call_center_sk", true),
        identifier_field("cs_catalog_page_sk", true),
        identifier_field("cs_ship_mode_sk", true),
        identifier_field("cs_warehouse_sk", true),
        identifier_field("cs_item_sk", false),
        identifier_field("cs_promo_sk", true),
        identifier_field("cs_order_number", false),
        Field::new("cs_quantity", DataType::Int32, true),
        Field::new("cs_wholesale_cost", DataType::Decimal128(7, 2), true),
        Field::new("cs_list_price", DataType::Decimal128(7, 2), true),
        Field::new("cs_sales_price", DataType::Decimal128(7, 2), true),
        Field::new("cs_ext_discount_amt", DataType::Decimal128(7, 2), true),
        Field::new("cs_ext_sales_price", DataType::Decimal128(7, 2), true),
        Field::new("cs_ext_wholesale_cost", DataType::Decimal128(7, 2), true),
        Field::new("cs_ext_list_price", DataType::Decimal128(7, 2), true),
        Field::new("cs_ext_tax", DataType::Decimal128(7, 2), true),
        Field::new("cs_coupon_amt", DataType::Decimal128(7, 2), true),
        Field::new("cs_ext_ship_cost", DataType::Decimal128(7, 2), true),
        Field::new("cs_net_paid", DataType::Decimal128(7, 2), true),
        Field::new("cs_net_paid_inc_tax", DataType::Decimal128(7, 2), true),
        Field::new("cs_net_paid_inc_ship", DataType::Decimal128(7, 2), true),
        Field::new("cs_net_paid_inc_ship_tax", DataType::Decimal128(7, 2), true),
        Field::new("cs_net_profit", DataType::Decimal128(7, 2), true),
    ],
    "catalog_returns" => [
        identifier_field("cr_returned_date_sk", true),
        identifier_field("cr_returned_time_sk", true),
        identifier_field("cr_item_sk", false),
        identifier_field("cr_refunded_customer_sk", true),
        identifier_field("cr_refunded_cdemo_sk", true),
        identifier_field("cr_refunded_hdemo_sk", true),
        identifier_field("cr_refunded_addr_sk", true),
        identifier_field("cr_returning_customer_sk", true),
        identifier_field("cr_returning_cdemo_sk", true),
        identifier_field("cr_returning_hdemo_sk", true),
        identifier_field("cr_returning_addr_sk", true),
        identifier_field("cr_call_center_sk", true),
        identifier_field("cr_catalog_page_sk", true),
        identifier_field("cr_ship_mode_sk", true),
        identifier_field("cr_warehouse_sk", true),
        identifier_field("cr_reason_sk", true),
        identifier_field("cr_order_number", false),
        Field::new("cr_return_quantity", DataType::Int32, true),
        Field::new("cr_return_amount", DataType::Decimal128(7, 2), true),
        Field::new("cr_return_tax", DataType::Decimal128(7, 2), true),
        Field::new("cr_return_amt_inc_tax", DataType::Decimal128(7, 2), true),
        Field::new("cr_fee", DataType::Decimal128(7, 2), true),
        Field::new("cr_return_ship_cost", DataType::Decimal128(7, 2), true),
        Field::new("cr_refunded_cash", DataType::Decimal128(7, 2), true),
        Field::new("cr_reversed_charge", DataType::Decimal128(7, 2), true),
        Field::new("cr_store_credit", DataType::Decimal128(7, 2), true),
        Field::new("cr_net_loss", DataType::Decimal128(7, 2), true),
    ],
    "customer" => [
        identifier_field("c_customer_sk", false),
        Field::new("c_customer_id", DataType::Utf8, false),
        identifier_field("c_current_cdemo_sk", true),
        identifier_field("c_current_hdemo_sk", true),
        identifier_field("c_current_addr_sk", true),
        identifier_field("c_first_shipto_date_sk", true),
        identifier_field("c_first_sales_date_sk", true),
        Field::new("c_salutation", DataType::Utf8, true),
        Field::new("c_first_name", DataType::Utf8, true),
        Field::new("c_last_name", DataType::Utf8, true),
        Field::new("c_preferred_cust_flag", DataType::Utf8, true),
        Field::new("c_birth_day", DataType::Int32, true),
        Field::new("c_birth_month", DataType::Int32, true),
        Field::new("c_birth_year", DataType::Int32, true),
        Field::new("c_birth_country", DataType::Utf8, true),
        Field::new("c_login", DataType::Utf8, true),
        Field::new("c_email_address", DataType::Utf8, true),
        identifier_field("c_last_review_date_sk", true),
    ],
    "customer_address" => [
        identifier_field("ca_address_sk", false),
        Field::new("ca_address_id", DataType::Utf8, false),
        Field::new("ca_street_number", DataType::Utf8, true),
        Field::new("ca_street_name", DataType::Utf8, true),
        Field::new("ca_street_type", DataType::Utf8, true),
        Field::new("ca_suite_number", DataType::Utf8, true),
        Field::new("ca_city", DataType::Utf8, true),
        Field::new("ca_county", DataType::Utf8, true),
        Field::new("ca_state", DataType::Utf8, true),
        Field::new("ca_zip", DataType::Utf8, true),
        Field::new("ca_country", DataType::Utf8, true),
        Field::new("ca_gmt_offset", DataType::Decimal128(5, 2), true),
        Field::new("ca_location_type", DataType::Utf8, true),
    ],
    "customer_demographics" => [
        identifier_field("cd_demo_sk", false),
        Field::new("cd_gender", DataType::Utf8, true),
        Field::new("cd_marital_status", DataType::Utf8, true),
        Field::new("cd_education_status", DataType::Utf8, true),
        Field::new("cd_purchase_estimate", DataType::Int32, true),
        Field::new("cd_credit_rating", DataType::Utf8, true),
        Field::new("cd_dep_count", DataType::Int32, true),
        Field::new("cd_dep_employed_count", DataType::Int32, true),
        Field::new("cd_dep_college_count", DataType::Int32, true),
    ],
    "date_dim" => [
        identifier_field("d_date_sk", false),
        Field::new("d_date_id", DataType::Utf8, false),
        Field::new("d_date", DataType::Date32, true),
        Field::new("d_month_seq", DataType::Int32, true),
        Field::new("d_week_seq", DataType::Int32, true),
        Field::new("d_quarter_seq", DataType::Int32, true),
        Field::new("d_year", DataType::Int32, true),
        Field::new("d_dow", DataType::Int32, true),
        Field::new("d_moy", DataType::Int32, true),
        Field::new("d_dom", DataType::Int32, true),
        Field::new("d_qoy", DataType::Int32, true),
        Field::new("d_fy_year", DataType::Int32, true),
        Field::new("d_fy_quarter_seq", DataType::Int32, true),
        Field::new("d_fy_week_seq", DataType::Int32, true),
        Field::new("d_day_name", DataType::Utf8, true),
        Field::new("d_quarter_name", DataType::Utf8, true),
        Field::new("d_holiday", DataType::Utf8, true),
        Field::new("d_weekend", DataType::Utf8, true),
        Field::new("d_following_holiday", DataType::Utf8, true),
        Field::new("d_first_dom", DataType::Int32, true),
        Field::new("d_last_dom", DataType::Int32, true),
        Field::new("d_same_day_ly", DataType::Int32, true),
        Field::new("d_same_day_lq", DataType::Int32, true),
        Field::new("d_current_day", DataType::Utf8, true),
        Field::new("d_current_week", DataType::Utf8, true),
        Field::new("d_current_month", DataType::Utf8, true),
        Field::new("d_current_quarter", DataType::Utf8, true),
        Field::new("d_current_year", DataType::Utf8, true),
    ],
    "income_band" => [
        identifier_field("ib_income_band_sk", false),
        Field::new("ib_lower_bound", DataType::Int32, true),
        Field::new("ib_upper_bound", DataType::Int32, true),
    ],
    "household_demographics" => [
        identifier_field("hd_demo_sk", false),
        identifier_field("hd_income_band_sk", true),
        Field::new("hd_buy_potential", DataType::Utf8, true),
        Field::new("hd_dep_count", DataType::Int32, true),
        Field::new("hd_vehicle_count", DataType::Int32, true),
    ],
    "inventory" => [
        identifier_field("inv_date_sk", false),
        identifier_field("inv_item_sk", false),
        identifier_field("inv_warehouse_sk", false),
        Field::new("inv_quantity_on_hand", DataType::Int32, true),
    ],
    "store" => [
        identifier_field("s_store_sk", false),
        Field::new("s_store_id", DataType::Utf8, false),
        Field::new("s_rec_start_date", DataType::Date32, true),
        Field::new("s_rec_end_date", DataType::Date32, true),
        identifier_field("s_closed_date_sk", true),
        Field::new("s_store_name", DataType::Utf8, true),
        Field::new("s_number_employees", DataType::Int32, true),
        Field::new("s_floor_space", DataType::Int32, true),
        Field::new("s_hours", DataType::Utf8, true),
        Field::new("s_manager", DataType::Utf8, true),
        Field::new("s_market_id", DataType::Int32, true),
        Field::new("s_geography_class", DataType::Utf8, true),
        Field::new("s_market_desc", DataType::Utf8, true),
        Field::new("s_market_manager", DataType::Utf8, true),
        Field::new("s_division_id", DataType::Int32, true),
        Field::new("s_division_name", DataType::Utf8, true),
        Field::new("s_company_id", DataType::Int32, true),
        Field::new("s_company_name", DataType::Utf8, true),
        Field::new("s_street_number", DataType::Utf8, true),
        Field::new("s_street_name", DataType::Utf8, true),
        Field::new("s_street_type", DataType::Utf8, true),
        Field::new("s_suite_number", DataType::Utf8, true),
        Field::new("s_city", DataType::Utf8, true),
        Field::new("s_county", DataType::Utf8, true),
        Field::new("s_state", DataType::Utf8, true),
        Field::new("s_zip", DataType::Utf8, true),
        Field::new("s_country", DataType::Utf8, true),
        Field::new("s_gmt_offset", DataType::Decimal128(5, 2), true),
        Field::new("s_tax_precentage", DataType::Decimal128(5, 2), true),
    ],
    "ship_mode" => [
        identifier_field("sm_ship_mode_sk", false),
        Field::new("sm_ship_mode_id", DataType::Utf8, false),
        Field::new("sm_type", DataType::Utf8, true),
        Field::new("sm_code", DataType::Utf8, true),
        Field::new("sm_carrier", DataType::Utf8, true),
        Field::new("sm_contract", DataType::Utf8, true),
    ],
    "reason" => [
        identifier_field("r_reason_sk", false),
        Field::new("r_reason_id", DataType::Utf8, false),
        Field::new("r_reason_desc", DataType::Utf8, true),
    ],
    "promotion" => [
        identifier_field("p_promo_sk", false),
        Field::new("p_promo_id", DataType::Utf8, false),
        identifier_field("p_start_date_sk", true),
        identifier_field("p_end_date_sk", true),
        identifier_field("p_item_sk", true),
        Field::new("p_cost", DataType::Decimal128(15, 2), true),
        Field::new("p_response_target", DataType::Int32, true),
        Field::new("p_promo_name", DataType::Utf8, true),
        Field::new("p_channel_dmail", DataType::Utf8, true),
        Field::new("p_channel_email", DataType::Utf8, true),
        Field::new("p_channel_catalog", DataType::Utf8, true),
        Field::new("p_channel_tv", DataType::Utf8, true),
        Field::new("p_channel_radio", DataType::Utf8, true),
        Field::new("p_channel_press", DataType::Utf8, true),
        Field::new("p_channel_event", DataType::Utf8, true),
        Field::new("p_channel_demo", DataType::Utf8, true),
        Field::new("p_channel_details", DataType::Utf8, true),
        Field::new("p_purpose", DataType::Utf8, true),
        Field::new("p_discount_active", DataType::Utf8, true),
    ],
    "item" => [
        identifier_field("i_item_sk", false),
        Field::new("i_item_id", DataType::Utf8, false),
        Field::new("i_rec_start_date", DataType::Date32, true),
        Field::new("i_rec_end_date", DataType::Date32, true),
        Field::new("i_item_desc", DataType::Utf8, true),
        Field::new("i_current_price", DataType::Decimal128(7, 2), true),
        Field::new("i_wholesale_cost", DataType::Decimal128(7, 2), true),
        Field::new("i_brand_id", DataType::Int32, true),
        Field::new("i_brand", DataType::Utf8, true),
        Field::new("i_class_id", DataType::Int32, true),
        Field::new("i_class", DataType::Utf8, true),
        Field::new("i_category_id", DataType::Int32, true),
        Field::new("i_category", DataType::Utf8, true),
        Field::new("i_manufact_id", DataType::Int32, true),
        Field::new("i_manufact", DataType::Utf8, true),
        Field::new("i_size", DataType::Utf8, true),
        Field::new("i_formulation", DataType::Utf8, true),
        Field::new("i_color", DataType::Utf8, true),
        Field::new("i_units", DataType::Utf8, true),
        Field::new("i_container", DataType::Utf8, true),
        Field::new("i_manager_id", DataType::Int32, true),
        Field::new("i_product_name", DataType::Utf8, true),
    ],
    "store_sales" => [
        identifier_field("ss_sold_date_sk", true),
        identifier_field("ss_sold_time_sk", true),
        identifier_field("ss_item_sk", false),
        identifier_field("ss_customer_sk", true),
        identifier_field("ss_cdemo_sk", true),
        identifier_field("ss_hdemo_sk", true),
        identifier_field("ss_addr_sk", true),
        identifier_field("ss_store_sk", true),
        identifier_field("ss_promo_sk", true),
        identifier_field("ss_ticket_number", false),
        Field::new("ss_quantity", DataType::Int32, true),
        Field::new("ss_wholesale_cost", DataType::Decimal128(7, 2), true),
        Field::new("ss_list_price", DataType::Decimal128(7, 2), true),
        Field::new("ss_sales_price", DataType::Decimal128(7, 2), true),
        Field::new("ss_ext_discount_amt", DataType::Decimal128(7, 2), true),
        Field::new("ss_ext_sales_price", DataType::Decimal128(7, 2), true),
        Field::new("ss_ext_wholesale_cost", DataType::Decimal128(7, 2), true),
        Field::new("ss_ext_list_price", DataType::Decimal128(7, 2), true),
        Field::new("ss_ext_tax", DataType::Decimal128(7, 2), true),
        Field::new("ss_coupon_amt", DataType::Decimal128(7, 2), true),
        Field::new("ss_net_paid", DataType::Decimal128(7, 2), true),
        Field::new("ss_net_paid_inc_tax", DataType::Decimal128(7, 2), true),
        Field::new("ss_net_profit", DataType::Decimal128(7, 2), true),
    ],
    "store_returns" => [
        identifier_field("sr_returned_date_sk", true),
        identifier_field("sr_return_time_sk", true),
        identifier_field("sr_item_sk", false),
        identifier_field("sr_customer_sk", true),
        identifier_field("sr_cdemo_sk", true),
        identifier_field("sr_hdemo_sk", true),
        identifier_field("sr_addr_sk", true),
        identifier_field("sr_store_sk", true),
        identifier_field("sr_reason_sk", true),
        identifier_field("sr_ticket_number", false),
        Field::new("sr_return_quantity", DataType::Int32, true),
        Field::new("sr_return_amt", DataType::Decimal128(7, 2), true),
        Field::new("sr_return_tax", DataType::Decimal128(7, 2), true),
        Field::new("sr_return_amt_inc_tax", DataType::Decimal128(7, 2), true),
        Field::new("sr_fee", DataType::Decimal128(7, 2), true),
        Field::new("sr_return_ship_cost", DataType::Decimal128(7, 2), true),
        Field::new("sr_refunded_cash", DataType::Decimal128(7, 2), true),
        Field::new("sr_reversed_charge", DataType::Decimal128(7, 2), true),
        Field::new("sr_store_credit", DataType::Decimal128(7, 2), true),
        Field::new("sr_net_loss", DataType::Decimal128(7, 2), true),
    ],
    "web_page" => [
        identifier_field("wp_web_page_sk", false),
        Field::new("wp_web_page_id", DataType::Utf8, false),
        Field::new("wp_rec_start_date", DataType::Date32, true),
        Field::new("wp_rec_end_date", DataType::Date32, true),
        identifier_field("wp_creation_date_sk", true),
        identifier_field("wp_access_date_sk", true),
        Field::new("wp_autogen_flag", DataType::Utf8, true),
        identifier_field("wp_customer_sk", true),
        Field::new("wp_url", DataType::Utf8, true),
        Field::new("wp_type", DataType::Utf8, true),
        Field::new("wp_char_count", DataType::Int32, true),
        Field::new("wp_link_count", DataType::Int32, true),
        Field::new("wp_image_count", DataType::Int32, true),
        Field::new("wp_max_ad_count", DataType::Int32, true),
    ],
    "warehouse" => [
        identifier_field("w_warehouse_sk", false),
        Field::new("w_warehouse_id", DataType::Utf8, false),
        Field::new("w_warehouse_name", DataType::Utf8, true),
        Field::new("w_warehouse_sq_ft", DataType::Int32, true),
        Field::new("w_street_number", DataType::Utf8, true),
        Field::new("w_street_name", DataType::Utf8, true),
        Field::new("w_street_type", DataType::Utf8, true),
        Field::new("w_suite_number", DataType::Utf8, true),
        Field::new("w_city", DataType::Utf8, true),
        Field::new("w_county", DataType::Utf8, true),
        Field::new("w_state", DataType::Utf8, true),
        Field::new("w_zip", DataType::Utf8, true),
        Field::new("w_country", DataType::Utf8, true),
        Field::new("w_gmt_offset", DataType::Decimal128(5, 2), true),
    ],
    "time_dim" => [
        identifier_field("t_time_sk", false),
        Field::new("t_time_id", DataType::Utf8, false),
        Field::new("t_time", DataType::Int32, true),
        Field::new("t_hour", DataType::Int32, true),
        Field::new("t_minute", DataType::Int32, true),
        Field::new("t_second", DataType::Int32, true),
        Field::new("t_am_pm", DataType::Utf8, true),
        Field::new("t_shift", DataType::Utf8, true),
        Field::new("t_sub_shift", DataType::Utf8, true),
        Field::new("t_meal_time", DataType::Utf8, true),
    ],
    "web_site" => [
        identifier_field("web_site_sk", false),
        Field::new("web_site_id", DataType::Utf8, false),
        Field::new("web_rec_start_date", DataType::Date32, true),
        Field::new("web_rec_end_date", DataType::Date32, true),
        Field::new("web_name", DataType::Utf8, true),
        identifier_field("web_open_date_sk", true),
        identifier_field("web_close_date_sk", true),
        Field::new("web_class", DataType::Utf8, true),
        Field::new("web_manager", DataType::Utf8, true),
        Field::new("web_mkt_id", DataType::Int32, true),
        Field::new("web_mkt_class", DataType::Utf8, true),
        Field::new("web_mkt_desc", DataType::Utf8, true),
        Field::new("web_market_manager", DataType::Utf8, true),
        Field::new("web_company_id", DataType::Int32, true),
        Field::new("web_company_name", DataType::Utf8, true),
        Field::new("web_street_number", DataType::Utf8, true),
        Field::new("web_street_name", DataType::Utf8, true),
        Field::new("web_street_type", DataType::Utf8, true),
        Field::new("web_suite_number", DataType::Utf8, true),
        Field::new("web_city", DataType::Utf8, true),
        Field::new("web_county", DataType::Utf8, true),
        Field::new("web_state", DataType::Utf8, true),
        Field::new("web_zip", DataType::Utf8, true),
        Field::new("web_country", DataType::Utf8, true),
        Field::new("web_gmt_offset", DataType::Decimal128(5, 2), true),
        Field::new("web_tax_percentage", DataType::Decimal128(5, 2), true),
    ],
    "web_sales" => [
        identifier_field("ws_sold_date_sk", true),
        identifier_field("ws_sold_time_sk", true),
        identifier_field("ws_ship_date_sk", true),
        identifier_field("ws_item_sk", false),
        identifier_field("ws_bill_customer_sk", true),
        identifier_field("ws_bill_cdemo_sk", true),
        identifier_field("ws_bill_hdemo_sk", true),
        identifier_field("ws_bill_addr_sk", true),
        identifier_field("ws_ship_customer_sk", true),
        identifier_field("ws_ship_cdemo_sk", true),
        identifier_field("ws_ship_hdemo_sk", true),
        identifier_field("ws_ship_addr_sk", true),
        identifier_field("ws_web_page_sk", true),
        identifier_field("ws_web_site_sk", true),
        identifier_field("ws_ship_mode_sk", true),
        identifier_field("ws_warehouse_sk", true),
        identifier_field("ws_promo_sk", true),
        identifier_field("ws_order_number", false),
        Field::new("ws_quantity", DataType::Int32, true),
        Field::new("ws_wholesale_cost", DataType::Decimal128(7, 2), true),
        Field::new("ws_list_price", DataType::Decimal128(7, 2), true),
        Field::new("ws_sales_price", DataType::Decimal128(7, 2), true),
        Field::new("ws_ext_discount_amt", DataType::Decimal128(7, 2), true),
        Field::new("ws_ext_sales_price", DataType::Decimal128(7, 2), true),
        Field::new("ws_ext_wholesale_cost", DataType::Decimal128(7, 2), true),
        Field::new("ws_ext_list_price", DataType::Decimal128(7, 2), true),
        Field::new("ws_ext_tax", DataType::Decimal128(7, 2), true),
        Field::new("ws_coupon_amt", DataType::Decimal128(7, 2), true),
        Field::new("ws_ext_ship_cost", DataType::Decimal128(7, 2), true),
        Field::new("ws_net_paid", DataType::Decimal128(7, 2), true),
        Field::new("ws_net_paid_inc_tax", DataType::Decimal128(7, 2), true),
        Field::new("ws_net_paid_inc_ship", DataType::Decimal128(7, 2), true),
        Field::new("ws_net_paid_inc_ship_tax", DataType::Decimal128(7, 2), true),
        Field::new("ws_net_profit", DataType::Decimal128(7, 2), true),
    ],
    "web_returns" => [
        identifier_field("wr_returned_date_sk", true),
        identifier_field("wr_returned_time_sk", true),
        identifier_field("wr_item_sk", false),
        identifier_field("wr_refunded_customer_sk", true),
        identifier_field("wr_refunded_cdemo_sk", true),
        identifier_field("wr_refunded_hdemo_sk", true),
        identifier_field("wr_refunded_addr_sk", true),
        identifier_field("wr_returning_customer_sk", true),
        identifier_field("wr_returning_cdemo_sk", true),
        identifier_field("wr_returning_hdemo_sk", true),
        identifier_field("wr_returning_addr_sk", true),
        identifier_field("wr_web_page_sk", true),
        identifier_field("wr_reason_sk", true),
        identifier_field("wr_order_number", false),
        Field::new("wr_return_quantity", DataType::Int32, true),
        Field::new("wr_return_amt", DataType::Decimal128(7, 2), true),
        Field::new("wr_return_tax", DataType::Decimal128(7, 2), true),
        Field::new("wr_return_amt_inc_tax", DataType::Decimal128(7, 2), true),
        Field::new("wr_fee", DataType::Decimal128(7, 2), true),
        Field::new("wr_return_ship_cost", DataType::Decimal128(7, 2), true),
        Field::new("wr_refunded_cash", DataType::Decimal128(7, 2), true),
        Field::new("wr_reversed_charge", DataType::Decimal128(7, 2), true),
        Field::new("wr_account_credit", DataType::Decimal128(7, 2), true),
        Field::new("wr_net_loss", DataType::Decimal128(7, 2), true),
    ],
}

fn identifier_field(name: &'static str, nullable: bool) -> Field {
    Field::new(name, DataType::Int64, nullable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn tpcds_table_inventory_is_complete() {
        assert_eq!(TPCDS_TABLE_NAMES.len(), 24);
        let mut names = HashSet::new();
        for &table in TPCDS_TABLE_NAMES {
            assert!(names.insert(table), "duplicate table {table}");
            assert!(
                !get_tpcds_table_schema(table).fields().is_empty(),
                "{table}"
            );
        }
    }

    #[test]
    fn resolves_trino_tpcds_schema_names() {
        assert_eq!(tpcds_schema_name_for_scale(0.01).unwrap(), "tpcds.tiny");
        assert_eq!(tpcds_schema_name_for_scale(1.0).unwrap(), "tpcds.sf1");
        assert_eq!(tpcds_schema_name_for_scale(10.0).unwrap(), "tpcds.sf10");
        assert_eq!(
            tpcds_schema_name_for_scale(100_000.0).unwrap(),
            "tpcds.sf100000"
        );
        for (scale, expected) in [
            (0.0, "positive and finite"),
            (-1.0, "positive and finite"),
            (f64::NAN, "positive and finite"),
            (f64::INFINITY, "positive and finite"),
            (f64::NEG_INFINITY, "positive and finite"),
            (0.001, "0.01 or a positive integer"),
            (0.1, "0.01 or a positive integer"),
            (1.5, "0.01 or a positive integer"),
            (100_001.0, "at most 100000"),
        ] {
            let error = tpcds_schema_name_for_scale(scale).unwrap_err();
            assert!(
                matches!(&error, DataFusionError::Plan(message) if message.contains(expected)),
                "{scale}: {error}"
            );
        }
    }

    #[test]
    fn store_sales_contains_nullable_decimal_columns() {
        let schema = get_tpcds_table_schema("store_sales");
        let field = schema.field_with_name("ss_net_profit").unwrap();
        assert!(field.is_nullable());
        assert_eq!(field.data_type(), &DataType::Decimal128(7, 2));
    }

    #[test]
    fn identifiers_use_canonical_int64() {
        let schema = get_tpcds_table_schema("store_sales");
        let field = schema.field_with_name("ss_ticket_number").unwrap();
        assert_eq!(field.data_type(), &DataType::Int64);

        let schema = get_tpcds_table_schema("customer");
        let field = schema.field_with_name("c_last_review_date_sk").unwrap();
        assert_eq!(field.data_type(), &DataType::Int64);
    }
}
