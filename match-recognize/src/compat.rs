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

//! Compatibility shims for running against Apache DataFusion 55.3 / Arrow 59.

pub(crate) mod coalesce;
pub(crate) mod ensure_requirements;
pub(crate) mod leaf_projections;
mod sort_pushdown;

use std::cmp::Ordering;
use std::sync::Arc;

use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{
    ArrowNativeType, DECIMAL128_MAX_PRECISION, Decimal128Type, DecimalType,
};
use datafusion::arrow::error::ArrowError;
use datafusion::common::{Result, Statistics, internal_err};
use datafusion::logical_expr::expr::WindowFunctionParams;
use datafusion::logical_expr::utils::{compare_sort_expr, generate_sort_key};
use datafusion::logical_expr::{Expr, LogicalPlan, LogicalPlanBuilder};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::operator_statistics::StatisticsRegistry;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};

/// Test-only alias + builder matching Arrow 60's `Metadata` against Arrow 59's
/// `HashMap<String, String>` metadata representation.
#[cfg(test)]
pub(crate) type Metadata = std::collections::HashMap<String, String>;

#[cfg(test)]
pub(crate) trait MetadataExt {
    fn with(self, key: &str, value: &str) -> Self;
}

#[cfg(test)]
impl MetadataExt for Metadata {
    fn with(mut self, key: &str, value: &str) -> Self {
        self.insert(key.to_string(), value.to_string());
        self
    }
}

/// Return `(start, len)` of the slice covered by an Arrow offset buffer.
#[inline]
pub(crate) fn offset_span<O: ArrowNativeType>(
    offsets: &OffsetBuffer<O>,
) -> (usize, usize) {
    let start = offsets.first().copied().unwrap().as_usize();
    (start, offsets.last().copied().unwrap().as_usize() - start)
}

/// Compute base plan statistics using `registry` when configured, falling back
/// to `StatisticsContext::new()`.
///
/// In DataFusion 55.3, `StatisticsRegistry::compute` falls back to an empty
/// `StatisticsContext::new()` whenever every registered provider returns
/// `Delegate`, dropping child statistics computed by custom providers beneath
/// projection or passthrough nodes. Appending the standard built-in providers
/// after the caller's providers restores DataFusion 56's bottom-up propagation.
pub(crate) fn compute_plan_statistics(
    plan: &dyn ExecutionPlan,
    registry: Option<&StatisticsRegistry>,
) -> Result<Arc<Statistics>> {
    match registry {
        Some(registry) if !registry.providers().is_empty() => {
            let mut providers = registry.providers().to_vec();
            providers.extend(
                StatisticsRegistry::default_with_builtin_providers()
                    .providers()
                    .iter()
                    .cloned(),
            );
            let combined = StatisticsRegistry::with_providers(providers);
            Ok(Arc::clone(combined.compute(plan)?.base_arc()))
        }
        Some(registry) => Ok(Arc::clone(registry.compute(plan)?.base_arc())),
        None => StatisticsContext::new().compute(plan, &StatisticsArgs::new()),
    }
}

/// Backport of DataFusion 56 `LogicalPlanBuilder::window_plan` allowing
/// single-`Alias`-wrapped window expressions in `group_window_expr_by_sort_keys`.
pub(crate) fn window_plan(
    input: LogicalPlan,
    window_exprs: impl IntoIterator<Item = Expr>,
) -> Result<LogicalPlan> {
    let mut plan = input;
    let mut groups: Vec<(_, Vec<Expr>)> = Vec::new();
    for expr in window_exprs {
        let inner = match &expr {
            Expr::Alias(alias) => alias.expr.as_ref(),
            _ => &expr,
        };
        let Expr::WindowFunction(window_fun) = inner else {
            return internal_err!("Impossibly got non-window expr {expr:?}");
        };
        let WindowFunctionParams {
            partition_by,
            order_by,
            ..
        } = &window_fun.as_ref().params;
        let sort_key = generate_sort_key(partition_by, order_by)?;
        if let Some((_, values)) = groups.iter_mut().find(|(key, _)| *key == sort_key) {
            values.push(expr);
        } else {
            groups.push((sort_key, vec![expr]));
        }
    }
    groups.sort_by(|(key_a, _), (key_b, _)| {
        for ((first, _), (second, _)) in key_a.iter().zip(key_b.iter()) {
            match compare_sort_expr(first, second, plan.schema()) {
                Ordering::Less => return Ordering::Less,
                Ordering::Greater => return Ordering::Greater,
                Ordering::Equal => {}
            }
        }
        key_b.len().cmp(&key_a.len())
    });
    for (_, exprs) in groups {
        plan = LogicalPlanBuilder::from(plan).window(exprs)?.build()?;
    }
    Ok(plan)
}

/// Convert an `f64` to an Arrow `Decimal128` raw `i128` value with rounding
/// and precision validation (backported from Arrow 60 `float_to_decimal`).
#[inline]
pub(crate) fn float_to_decimal128(
    input: f64,
    precision: u8,
    scale: i8,
) -> std::result::Result<i128, ArrowError> {
    if precision == 0
        || precision > DECIMAL128_MAX_PRECISION
        || scale > precision as i8
        || scale < -(DECIMAL128_MAX_PRECISION as i8)
    {
        return Err(ArrowError::InvalidArgumentError(format!(
            "Invalid Decimal128 precision ({precision}) or scale ({scale})"
        )));
    }
    let scaled = (10_f64.powi(i32::from(scale)) * input).round();
    // 2^127 is exact in IEEE 754 f64; any value outside [-2^127, 2^127)
    // (including NaN and infinities) overflows i128.
    const TWO_POW_127: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
    if !scaled.is_finite() || !(-TWO_POW_127..TWO_POW_127).contains(&scaled) {
        return Err(ArrowError::CastError(format!(
            "Cannot cast to Decimal128({precision}, {scale}). Overflowing on {input:?}"
        )));
    }
    let value = scaled as i128;
    if Decimal128Type::is_valid_decimal_precision(value, precision) {
        Ok(value)
    } else {
        Err(
            Decimal128Type::validate_decimal_precision(value, precision, scale)
                .unwrap_err(),
        )
    }
}

/// Float normalization and total-order helpers backported from DataFusion 56
/// `datafusion_common::float_semantics`.
pub(crate) mod float_semantics {
    use std::cmp::Ordering;
    use std::sync::Arc;

    use datafusion::arrow::array::{
        Array, ArrayData, ArrayRef, AsArray, downcast_array, make_array,
    };
    use datafusion::arrow::datatypes::{
        ArrowPrimitiveType, DataType, Float16Type, Float32Type, Float64Type,
    };
    use datafusion::common::ScalarValue;

    type F16 = <Float16Type as ArrowPrimitiveType>::Native;

    pub(crate) trait FloatSemantics: Copy {
        fn needs_normalization(self) -> bool;
        fn normalize(self) -> Self;
        #[allow(dead_code)]
        fn compare(self, other: Self) -> Ordering;
    }

    macro_rules! impl_float_semantics {
        ($(($t:ty, $bits:ty, $zero:expr)),+ $(,)?) => {
            $(impl FloatSemantics for $t {
                #[inline]
                fn needs_normalization(self) -> bool {
                    self.to_bits() == 1 << (<$bits>::BITS - 1)
                }

                #[inline]
                fn normalize(self) -> Self {
                    if self.needs_normalization() { $zero } else { self }
                }

                #[inline]
                fn compare(self, other: Self) -> Ordering {
                    self.total_cmp(&other)
                }
            })+
        };
    }

    impl_float_semantics!((f32, u32, 0.0), (f64, u64, 0.0));

    #[inline]
    fn normalize_f16(v: F16) -> F16 {
        if v.to_bits() == 1 << 15 { F16::ZERO } else { v }
    }

    #[inline]
    pub(crate) fn normalize_float<T: FloatSemantics>(v: T) -> T {
        v.normalize()
    }

    pub(crate) fn normalize_floats(array: &ArrayRef) -> ArrayRef {
        match array.data_type() {
            DataType::Float16 => {
                let arr = array.as_primitive::<Float16Type>();
                if !arr.values().iter().any(|v| v.to_bits() == 1 << 15) {
                    return Arc::clone(array);
                }
                Arc::new(arr.unary::<_, Float16Type>(normalize_f16))
            }
            DataType::Float32 => normalize_primitive::<Float32Type>(array),
            DataType::Float64 => normalize_primitive::<Float64Type>(array),
            dt if has_float_leaf(dt) => {
                let data = array.to_data();
                let children = data
                    .child_data()
                    .iter()
                    .map(|child| normalize_floats(&make_array(child.clone())).to_data())
                    .collect::<Vec<_>>();
                if children
                    .iter()
                    .zip(data.child_data())
                    .all(|(new, old)| new.ptr_eq(old))
                {
                    return Arc::clone(array);
                }
                make_array(
                    data.into_builder()
                        .child_data(children)
                        .build()
                        .expect("rewriting float leaves preserves the array layout"),
                )
            }
            _ => Arc::clone(array),
        }
    }

    fn normalize_primitive<T>(array: &ArrayRef) -> ArrayRef
    where
        T: ArrowPrimitiveType,
        T::Native: FloatSemantics,
    {
        let arr = array.as_primitive::<T>();
        if !arr.values().iter().any(|v| v.needs_normalization()) {
            return Arc::clone(array);
        }
        Arc::new(arr.unary::<_, T>(normalize_float))
    }

    pub(crate) fn has_float_leaf(data_type: &DataType) -> bool {
        match data_type {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => true,
            DataType::List(f)
            | DataType::LargeList(f)
            | DataType::ListView(f)
            | DataType::LargeListView(f)
            | DataType::FixedSizeList(f, _)
            | DataType::Map(f, _)
            | DataType::RunEndEncoded(_, f) => has_float_leaf(f.data_type()),
            DataType::Struct(fields) => {
                fields.iter().any(|f| has_float_leaf(f.data_type()))
            }
            DataType::Union(fields, _) => {
                fields.iter().any(|(_, f)| has_float_leaf(f.data_type()))
            }
            DataType::Dictionary(_, values) => has_float_leaf(values),
            _ => false,
        }
    }

    /// Backport of DataFusion 56 `ScalarValue::normalize`.
    pub(crate) fn normalize_scalar(mut scalar: ScalarValue) -> ScalarValue {
        fn normalize_array<A: Array + From<ArrayData> + 'static>(array: &mut Arc<A>) {
            let original: ArrayRef = Arc::clone(array) as ArrayRef;
            let normalized = normalize_floats(&original);
            if !Arc::ptr_eq(&original, &normalized) {
                *array = Arc::new(downcast_array(normalized.as_ref()));
            }
        }

        fn normalize(scalar: &mut ScalarValue) {
            match scalar {
                ScalarValue::Float16(Some(value)) => *value = normalize_f16(*value),
                ScalarValue::Float32(Some(value)) => *value = normalize_float(*value),
                ScalarValue::Float64(Some(value)) => *value = normalize_float(*value),
                ScalarValue::FixedSizeList(array) => normalize_array(array),
                ScalarValue::List(array) => normalize_array(array),
                ScalarValue::LargeList(array) => normalize_array(array),
                ScalarValue::ListView(array) => normalize_array(array),
                ScalarValue::LargeListView(array) => normalize_array(array),
                ScalarValue::Struct(array) => normalize_array(array),
                ScalarValue::Map(array) => normalize_array(array),
                ScalarValue::Union(Some((_, value)), _, _)
                | ScalarValue::Dictionary(_, value)
                | ScalarValue::RunEndEncoded(_, _, value) => normalize(value),
                _ => {}
            }
        }

        normalize(&mut scalar);
        scalar
    }
}

/// Plan sanity checking helpers backported from DataFusion 56
/// `datafusion_physical_optimizer::sanity_checker`.
pub(crate) mod sanity_checker {
    use std::sync::Arc;

    use datafusion::common::Result;
    #[cfg(test)]
    use datafusion::common::config::OptimizerOptions;
    use datafusion::common::plan_err;
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::physical_expr_common::sort_expr::format_physical_sort_requirement_list;
    #[cfg(test)]
    use datafusion::physical_optimizer::sanity_checker::check_plan_sanity;
    use datafusion::physical_plan::{
        ChildSatisfactionOptions, ExecutionPlan, ExecutionPlanProperties, get_plan_string,
    };

    #[cfg(test)]
    pub(crate) fn check_plan_tree_sanity(
        plan: &Arc<dyn ExecutionPlan>,
        optimizer_options: &OptimizerOptions,
    ) -> Result<()> {
        fn check_recursive(
            plan: &Arc<dyn ExecutionPlan>,
            optimizer_options: &OptimizerOptions,
        ) -> Result<TreeNodeRecursion> {
            plan.apply_children(|child| check_recursive(child, optimizer_options))?;
            check_plan_sanity(plan, optimizer_options)?;
            Ok(TreeNodeRecursion::Continue)
        }
        check_recursive(plan, optimizer_options)?;
        Ok(())
    }

    pub(crate) fn check_input_requirements(plan: &Arc<dyn ExecutionPlan>) -> Result<()> {
        let input_distributions = plan.input_distribution_requirements();

        for (((idx, child), sort_req), dist_req) in plan
            .children()
            .into_iter()
            .enumerate()
            .zip(plan.required_input_ordering())
            .zip(input_distributions.per_child_distributions())
        {
            let child_eq_props = child.equivalence_properties();
            if let Some(sort_req) = sort_req {
                let sort_req = sort_req.into_single();
                if !child_eq_props.ordering_satisfy_requirement(sort_req.clone())? {
                    let plan_str = get_plan_string(plan);
                    return plan_err!(
                        "Plan: {:?} does not satisfy order requirements: {}. Child-{} order: {}",
                        plan_str,
                        format_physical_sort_requirement_list(&sort_req),
                        idx,
                        child_eq_props.oeq_class()
                    );
                }
            }

            if !input_distributions
                .child_satisfaction(
                    idx,
                    child.as_ref(),
                    ChildSatisfactionOptions::new().with_allow_subset(true),
                )?
                .is_satisfied()
            {
                let plan_str = get_plan_string(plan);
                return plan_err!(
                    "Plan: {:?} does not satisfy distribution requirements: {}. Child-{} output partitioning: {}",
                    plan_str,
                    dist_req,
                    idx,
                    child.output_partitioning()
                );
            }
        }

        Ok(())
    }

    pub(crate) fn input_requirements_hold(plan: &Arc<dyn ExecutionPlan>) -> bool {
        fn check_recursive(plan: &Arc<dyn ExecutionPlan>) -> Result<TreeNodeRecursion> {
            plan.apply_children(check_recursive)?;
            check_input_requirements(plan)?;
            Ok(TreeNodeRecursion::Continue)
        }
        check_recursive(plan).is_ok()
    }
}

/// Deduplicated Arrow `RecordBatch` buffer and array-object memory accounting
/// backported from DataFusion 56 `datafusion_common::utils::memory`.
pub(crate) mod memory {
    use std::collections::hash_map::Entry;
    use std::collections::{HashMap, HashSet};
    use std::num::NonZero;
    use std::sync::Arc;

    use datafusion::arrow::array::{
        Array, ArrayData, ArrayRef, AsArray, GenericByteArray, GenericByteViewArray,
        GenericListArray, GenericListViewArray, OffsetSizeTrait, RunArray,
        downcast_primitive_array,
    };
    use datafusion::arrow::buffer::Buffer;
    use datafusion::arrow::datatypes::{
        ByteArrayType, ByteViewType, DataType, Int8Type, Int16Type, Int32Type, Int64Type,
        RunEndIndexType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    };
    use datafusion::arrow::record_batch::RecordBatch;

    #[derive(Debug, Default)]
    pub(crate) struct RecordBatchMemoryCounter {
        counted_buffers: HashMap<NonZero<usize>, usize>,
        counted_arrays: HashSet<usize>,
        memory_usage: usize,
    }

    impl RecordBatchMemoryCounter {
        pub(crate) fn new() -> Self {
            Self::default()
        }

        pub(crate) fn count_batch(&mut self, batch: &RecordBatch) -> usize {
            let prev = self.memory_usage;
            for array in batch.columns() {
                visit_array_buffers(array.as_ref(), self);
            }
            self.memory_usage - prev
        }

        pub(crate) fn count_array(&mut self, array: &dyn Array) -> usize {
            let prev = self.memory_usage;
            visit_array_buffers(array, self);
            self.memory_usage - prev
        }

        pub(crate) fn count_batch_with_array_overhead(
            &mut self,
            batch: &RecordBatch,
        ) -> usize {
            let mut total_size = self.count_batch(batch);
            let mut array_overhead = 0;
            for array in batch.columns() {
                array_overhead +=
                    count_unique_array_object_memory_size(array, &mut |id| {
                        self.counted_arrays.insert(id)
                    });
            }
            total_size += array_overhead;
            self.memory_usage += array_overhead;
            total_size
        }

        pub(crate) fn memory_usage(&self) -> usize {
            self.memory_usage
        }
    }

    impl BufferVisitor for RecordBatchMemoryCounter {
        fn visit(&mut self, buffer: &Buffer) {
            let counted = self
                .counted_buffers
                .entry(buffer.data_ptr().addr())
                .or_insert(0);
            let growth = buffer.capacity().saturating_sub(*counted);
            *counted += growth;
            self.memory_usage += growth;
        }
    }

    #[derive(Debug, Default)]
    pub(crate) struct RecordBatchMemoryTracker {
        counted_buffers: HashMap<NonZero<usize>, (u32, usize)>,
        counted_arrays: HashMap<usize, u32>,
        memory_usage: usize,
    }

    impl RecordBatchMemoryTracker {
        pub(crate) fn new() -> Self {
            Self::default()
        }

        pub(crate) fn count_batch(&mut self, batch: &RecordBatch) -> usize {
            let prev = self.memory_usage;
            for array in batch.columns() {
                visit_array_buffers(array.as_ref(), self);
            }
            self.memory_usage - prev
        }

        pub(crate) fn count_array(&mut self, array: &dyn Array) -> usize {
            let prev = self.memory_usage;
            visit_array_buffers(array, self);
            self.memory_usage - prev
        }

        pub(crate) fn count_batch_with_array_overhead(
            &mut self,
            batch: &RecordBatch,
        ) -> usize {
            let mut total_size = self.count_batch(batch);
            let mut array_overhead = 0;
            for array in batch.columns() {
                array_overhead +=
                    count_unique_array_object_memory_size(array, &mut |id| {
                        let count = self.counted_arrays.entry(id).or_insert(0);
                        *count += 1;
                        *count == 1
                    });
            }
            total_size += array_overhead;
            self.memory_usage += array_overhead;
            total_size
        }

        pub(crate) fn uncount_batch(&mut self, batch: &RecordBatch) -> usize {
            let prev = self.memory_usage;
            for array in batch.columns() {
                visit_array_buffers(array.as_ref(), &mut Uncount(self));
            }
            prev - self.memory_usage
        }

        pub(crate) fn uncount_array(&mut self, array: &dyn Array) -> usize {
            let prev = self.memory_usage;
            visit_array_buffers(array, &mut Uncount(self));
            prev - self.memory_usage
        }

        pub(crate) fn uncount_batch_with_array_overhead(
            &mut self,
            batch: &RecordBatch,
        ) -> usize {
            let mut total_released = self.uncount_batch(batch);
            let mut array_overhead = 0;
            for array in batch.columns() {
                array_overhead +=
                    count_unique_array_object_memory_size(array, &mut |id| match self
                        .counted_arrays
                        .get_mut(&id)
                    {
                        Some(count) if *count > 1 => {
                            *count -= 1;
                            false
                        }
                        Some(_) => {
                            self.counted_arrays.remove(&id);
                            true
                        }
                        None => false,
                    });
            }
            total_released += array_overhead;
            self.memory_usage -= array_overhead;
            total_released
        }

        pub(crate) fn memory_usage(&self) -> usize {
            self.memory_usage
        }
    }

    impl BufferVisitor for RecordBatchMemoryTracker {
        fn visit(&mut self, buffer: &Buffer) {
            let (count, counted) = self
                .counted_buffers
                .entry(buffer.data_ptr().addr())
                .or_insert((0, 0));
            *count += 1;
            let growth = buffer.capacity().saturating_sub(*counted);
            *counted += growth;
            self.memory_usage += growth;
        }
    }

    struct Uncount<'a>(&'a mut RecordBatchMemoryTracker);

    impl BufferVisitor for Uncount<'_> {
        fn visit(&mut self, buffer: &Buffer) {
            if let Entry::Occupied(mut entry) =
                self.0.counted_buffers.entry(buffer.data_ptr().addr())
            {
                let (count, _) = entry.get_mut();
                *count -= 1;
                if *count == 0 {
                    let (_, capacity) = entry.remove();
                    self.0.memory_usage -= capacity;
                }
            }
        }
    }

    trait BufferVisitor {
        fn visit(&mut self, buffer: &Buffer);
    }

    fn visit_array_buffers(array: &dyn Array, visitor: &mut impl BufferVisitor) {
        if let Some(nulls) = array.nulls() {
            visitor.visit(nulls.buffer());
        }

        downcast_primitive_array! {
            array => visitor.visit(array.values().inner()),
            DataType::Null => {}
            DataType::Boolean => visitor.visit(array.as_boolean().values().inner()),
            DataType::Binary => visit_byte_array_buffers(array.as_binary::<i32>(), visitor),
            DataType::LargeBinary => visit_byte_array_buffers(array.as_binary::<i64>(), visitor),
            DataType::Utf8 => visit_byte_array_buffers(array.as_string::<i32>(), visitor),
            DataType::LargeUtf8 => visit_byte_array_buffers(array.as_string::<i64>(), visitor),
            DataType::BinaryView => {
                visit_byte_view_array_buffers(array.as_binary_view(), visitor)
            }
            DataType::Utf8View => visit_byte_view_array_buffers(array.as_string_view(), visitor),
            DataType::FixedSizeBinary(_) => visitor.visit(array.as_fixed_size_binary().values()),
            DataType::List(_) => visit_list_array_buffers(array.as_list::<i32>(), visitor),
            DataType::LargeList(_) => visit_list_array_buffers(array.as_list::<i64>(), visitor),
            DataType::ListView(_) => {
                visit_list_view_array_buffers(array.as_list_view::<i32>(), visitor)
            }
            DataType::LargeListView(_) => {
                visit_list_view_array_buffers(array.as_list_view::<i64>(), visitor)
            }
            DataType::FixedSizeList(_, _) => {
                visit_array_buffers(array.as_fixed_size_list().values().as_ref(), visitor)
            }
            DataType::Struct(_) => {
                for child in array.as_struct().columns() {
                    visit_array_buffers(child.as_ref(), visitor);
                }
            }
            DataType::Union(_, _) => {
                let array = array.as_union();
                visitor.visit(array.type_ids().inner());
                if let Some(offsets) = array.offsets() {
                    visitor.visit(offsets.inner());
                }
                for (type_id, _) in array.fields().iter() {
                    visit_array_buffers(array.child(type_id).as_ref(), visitor);
                }
            }
            DataType::Dictionary(_, _) => {
                let array = array.as_any_dictionary();
                visit_array_buffers(array.keys(), visitor);
                visit_array_buffers(array.values().as_ref(), visitor);
            }
            DataType::Map(_, _) => {
                let array = array.as_map();
                visitor.visit(array.offsets().inner().inner());
                visit_array_buffers(array.entries(), visitor);
            }
            DataType::RunEndEncoded(run_ends, _) => match run_ends.data_type() {
                DataType::Int16 => visit_run_array_buffers::<Int16Type>(array, visitor),
                DataType::Int32 => visit_run_array_buffers::<Int32Type>(array, visitor),
                DataType::Int64 => visit_run_array_buffers::<Int64Type>(array, visitor),
                _ => visit_array_data_buffers(&array.to_data(), visitor),
            },
            _ => visit_array_data_buffers(&array.to_data(), visitor),
        }
    }

    fn visit_byte_array_buffers<T: ByteArrayType>(
        array: &GenericByteArray<T>,
        visitor: &mut impl BufferVisitor,
    ) {
        visitor.visit(array.offsets().inner().inner());
        visitor.visit(array.values());
    }

    fn visit_byte_view_array_buffers<T: ByteViewType>(
        array: &GenericByteViewArray<T>,
        visitor: &mut impl BufferVisitor,
    ) {
        visitor.visit(array.views().inner());
        for buffer in array.data_buffers().iter() {
            visitor.visit(buffer);
        }
    }

    fn visit_list_array_buffers<O: OffsetSizeTrait>(
        array: &GenericListArray<O>,
        visitor: &mut impl BufferVisitor,
    ) {
        visitor.visit(array.offsets().inner().inner());
        visit_array_buffers(array.values().as_ref(), visitor);
    }

    fn visit_list_view_array_buffers<O: OffsetSizeTrait>(
        array: &GenericListViewArray<O>,
        visitor: &mut impl BufferVisitor,
    ) {
        visitor.visit(array.offsets().inner());
        visitor.visit(array.sizes().inner());
        visit_array_buffers(array.values().as_ref(), visitor);
    }

    fn visit_run_array_buffers<R: RunEndIndexType>(
        array: &dyn Array,
        visitor: &mut impl BufferVisitor,
    ) {
        if let Some(array) = array.as_any().downcast_ref::<RunArray<R>>() {
            visitor.visit(array.run_ends().inner().inner());
            visit_array_buffers(array.values().as_ref(), visitor);
        } else {
            visit_array_data_buffers(&array.to_data(), visitor);
        }
    }

    fn visit_array_data_buffers(
        array_data: &ArrayData,
        visitor: &mut impl BufferVisitor,
    ) {
        for buffer in array_data.buffers() {
            visitor.visit(buffer);
        }
        if let Some(nulls) = array_data.nulls() {
            visitor.visit(nulls.buffer());
        }
        for child in array_data.child_data() {
            visit_array_data_buffers(child, visitor);
        }
    }

    fn count_unique_array_object_memory_size(
        array: &ArrayRef,
        first_seen: &mut impl FnMut(usize) -> bool,
    ) -> usize {
        let array_ptr = Arc::as_ptr(array).cast::<()>() as usize;
        if !first_seen(array_ptr) {
            return 0;
        }

        let children = array_children(array);
        let children_overhead: usize = children
            .iter()
            .map(|child| child.get_array_memory_size() - child.get_buffer_memory_size())
            .sum();
        let own_overhead = array.get_array_memory_size()
            - array.get_buffer_memory_size()
            - children_overhead;

        own_overhead
            + children
                .into_iter()
                .map(|child| count_unique_array_object_memory_size(child, first_seen))
                .sum::<usize>()
    }

    fn array_children(array: &ArrayRef) -> Vec<&ArrayRef> {
        match array.data_type() {
            DataType::Struct(_) => array.as_struct().columns().iter().collect(),
            DataType::List(_) => vec![array.as_list::<i32>().values()],
            DataType::LargeList(_) => vec![array.as_list::<i64>().values()],
            DataType::ListView(_) => vec![array.as_list_view::<i32>().values()],
            DataType::LargeListView(_) => vec![array.as_list_view::<i64>().values()],
            DataType::FixedSizeList(_, _) => vec![array.as_fixed_size_list().values()],
            DataType::Map(_, _) => {
                let map = array.as_map();
                vec![map.keys(), map.values()]
            }
            DataType::Union(_, _) => {
                let union = array.as_union();
                union
                    .fields()
                    .iter()
                    .map(|(type_id, _)| union.child(type_id))
                    .collect()
            }
            DataType::Dictionary(key_type, _) => match key_type.as_ref() {
                DataType::Int8 => vec![array.as_dictionary::<Int8Type>().values()],
                DataType::Int16 => vec![array.as_dictionary::<Int16Type>().values()],
                DataType::Int32 => vec![array.as_dictionary::<Int32Type>().values()],
                DataType::Int64 => vec![array.as_dictionary::<Int64Type>().values()],
                DataType::UInt8 => vec![array.as_dictionary::<UInt8Type>().values()],
                DataType::UInt16 => vec![array.as_dictionary::<UInt16Type>().values()],
                DataType::UInt32 => vec![array.as_dictionary::<UInt32Type>().values()],
                DataType::UInt64 => vec![array.as_dictionary::<UInt64Type>().values()],
                _ => unreachable!("invalid dictionary key type: {key_type}"),
            },
            DataType::RunEndEncoded(run_ends, _) => match run_ends.data_type() {
                DataType::Int16 => array
                    .as_any()
                    .downcast_ref::<RunArray<Int16Type>>()
                    .map(|array| vec![array.values()])
                    .unwrap_or_default(),
                DataType::Int32 => array
                    .as_any()
                    .downcast_ref::<RunArray<Int32Type>>()
                    .map(|array| vec![array.values()])
                    .unwrap_or_default(),
                DataType::Int64 => array
                    .as_any()
                    .downcast_ref::<RunArray<Int64Type>>()
                    .map(|array| vec![array.values()])
                    .unwrap_or_default(),
                _ => vec![],
            },
            _ => vec![],
        }
    }
}
