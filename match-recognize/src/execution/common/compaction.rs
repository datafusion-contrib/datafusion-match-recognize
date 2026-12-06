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

//! Resumable 3-stage flat Arrow compaction (`Plan -> Pre-admit -> Chunked Fill`)
//! for detaching retained streaming keys and pinned rows from upstream batches.

use std::sync::Arc;

use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::{array::*, buffer::*, datatypes::*};
use datafusion::common::{DataFusionError, Result, internal_err};
use datafusion::execution::memory_pool::MemoryReservation;

use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE as BATCH;

const COPY_CHUNK_BYTES: usize = 64 * 1024;
const DEFAULT_MAX_VIEW_BLOCK: usize = i32::MAX as usize;
/// Conservative per-column allowance added at Stage 2 pre-fill admission to
/// cover Arrow array objects, buffer handles, and builder overhead during fill.
const PER_COLUMN_FILL_OVERHEAD_BYTES: usize = 640;

fn overflow() -> DataFusionError {
    DataFusionError::ResourcesExhausted("MATCH_RECOGNIZE compacted size overflow".into())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(overflow)
}
fn padded(b: usize) -> Result<usize> {
    b.checked_next_multiple_of(64).ok_or_else(overflow)
}

/// Returns `true` when `dt` is a flat (non-nested) Arrow layout supported by
/// [`FlatCompactionJob`].
pub(crate) fn supports_flat_compaction(dt: &DataType) -> bool {
    dt.is_primitive()
        || matches!(
            dt,
            DataType::Null
                | DataType::Boolean
                | DataType::FixedSizeBinary(_)
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::Utf8View
                | DataType::BinaryView
        )
}

/// Upfront Stage 1 planning storage (`num_cols * size_of::<FlatColPlan>()`) to
/// pre-admit on the memory pool before constructing [`FlatCompactionJob`].
pub(crate) fn plan_storage_bytes(num_cols: usize) -> Result<usize> {
    mul(num_cols, size_of::<FlatColPlan>())
}

/// Retained Arrow array memory for a freshly compacted flat [`RecordBatch`].
///
/// Freshly compacted flat columns own their buffers exclusively, so summing
/// each column directly avoids allocating temporary deduplication tables.
pub(crate) fn flat_batch_memory_bytes(batch: &RecordBatch) -> Result<usize> {
    batch
        .columns()
        .iter()
        .try_fold(0usize, |acc, col| add(acc, col.get_array_memory_size()))
}

/// Returns `true` when `dt` uses signed 32-bit byte offsets (`Utf8` / `Binary`).
pub(crate) fn is_i32_offset_type(dt: &DataType) -> bool {
    matches!(dt, DataType::Utf8 | DataType::Binary)
}

/// Non-null payload byte length of `row` in a `Utf8` or `Binary` array.
pub(crate) fn i32_offset_value_len(arr: &dyn Array, dt: &DataType, row: usize) -> usize {
    if arr.is_null(row) {
        0
    } else {
        byte_slice(arr, dt, row).len()
    }
}

fn fixed_width(dt: &DataType) -> Option<usize> {
    match dt {
        DataType::FixedSizeBinary(w) => usize::try_from(*w).ok(),
        _ => dt.primitive_width(),
    }
}

fn offset_width(dt: &DataType) -> Option<usize> {
    match dt {
        DataType::Utf8 | DataType::Binary => Some(4),
        DataType::LargeUtf8 | DataType::LargeBinary => Some(8),
        _ => None,
    }
}

struct FlatColPlan {
    dt: DataType,
    has_nulls: bool,
    payload: usize,
    // Inline first byte-view block (0 heap allocs for 0/1-block columns); extra blocks pre-admit on growth.
    first: Option<usize>,
    extra: Vec<usize>,
}

impl FlatColPlan {
    fn new(dt: DataType) -> Result<Self> {
        if !supports_flat_compaction(&dt)
            || matches!(dt, DataType::FixedSizeBinary(w) if w < 0)
        {
            return internal_err!("unsupported flat compaction type: {dt}");
        }
        Ok(Self {
            dt,
            has_nulls: false,
            payload: 0,
            first: None,
            extra: Vec::new(),
        })
    }

    fn observe(
        &mut self,
        arr: &dyn Array,
        r: usize,
        max: usize,
        mem: &MemoryReservation,
    ) -> Result<()> {
        if self.dt == DataType::Null {
            return Ok(());
        }
        if arr.is_null(r) {
            self.has_nulls = true;
            return Ok(());
        }
        if offset_width(&self.dt).is_some() {
            self.payload = add(self.payload, byte_slice(arr, &self.dt, r).len())?;
        } else if matches!(self.dt, DataType::Utf8View | DataType::BinaryView) {
            let len = (view_at(arr, &self.dt, r).0 as u32) as usize;
            if len <= 12 {
                return Ok(());
            }
            if let Some(c) = self.extra.last_mut().or(self.first.as_mut())
                && *c <= max
                && c.saturating_add(len) <= max
            {
                *c += len;
            } else if self.first.is_none() {
                self.first = Some(len);
            } else {
                let cap = self.extra.capacity();
                if self.extra.len() == cap {
                    let new = if cap == 0 { 4 } else { mul(cap, 2)? };
                    let delta = mul(new - cap, size_of::<usize>())?;
                    mem.try_grow(delta)?;
                    if self.extra.try_reserve_exact(new - cap).is_err() {
                        mem.shrink(delta);
                        return Err(overflow());
                    }
                }
                self.extra.push(len);
            }
        }
        Ok(())
    }

    fn planned_bytes(&self, rows: usize) -> Result<usize> {
        let b = padded(usize::from(self.has_nulls) * rows.div_ceil(8))?;
        if let Some(w) = fixed_width(&self.dt) {
            return add(b, padded(mul(rows, w)?)?);
        }
        if let Some(ow) = offset_width(&self.dt) {
            if (ow == 4 && i32::try_from(self.payload).is_err())
                || i64::try_from(self.payload).is_err()
            {
                return Err(overflow());
            }
            let offs = padded(mul(add(rows, 1)?, ow)?)?;
            return add(add(b, offs)?, padded(self.payload)?);
        }
        match &self.dt {
            DataType::Null => Ok(0),
            DataType::Boolean => add(b, padded(rows.div_ceil(8))?),
            DataType::Utf8View | DataType::BinaryView => {
                let nb = usize::from(self.first.is_some()) + self.extra.len();
                u32::try_from(nb).map_err(|_| overflow())?;
                let hdr = add(padded(mul(rows, 16)?)?, mul(nb, size_of::<Buffer>())?)?;
                self.first
                    .into_iter()
                    .chain(self.extra.iter().copied())
                    .try_fold(add(b, hdr)?, |acc, sz| add(acc, padded(sz)?))
            }
            _ => unreachable!(),
        }
    }
}

enum BufData {
    Null,
    Bool(BooleanBufferBuilder),
    Fixed(MutableBuffer, usize),
    Bytes(MutableBuffer, MutableBuffer, bool),
    Views(MutableBuffer, Vec<Buffer>, Option<MutableBuffer>),
}

struct ColBuf {
    nulls: Option<BooleanBufferBuilder>,
    data: BufData,
    part: usize,
}

impl ColBuf {
    fn from_plan(p: &FlatColPlan, rows: usize) -> Result<Self> {
        let data = if let Some(w) = fixed_width(&p.dt) {
            BufData::Fixed(MutableBuffer::with_capacity(mul(rows, w)?), w)
        } else if let Some(ow) = offset_width(&p.dt) {
            let mut offs = MutableBuffer::with_capacity(mul(add(rows, 1)?, ow)?);
            offs.extend_zeros(ow);
            BufData::Bytes(offs, MutableBuffer::with_capacity(p.payload), ow == 8)
        } else {
            match &p.dt {
                DataType::Null => BufData::Null,
                DataType::Boolean => BufData::Bool(BooleanBufferBuilder::new(rows)),
                DataType::Utf8View | DataType::BinaryView => BufData::Views(
                    MutableBuffer::with_capacity(mul(rows, 16)?),
                    Vec::with_capacity(usize::from(p.first.is_some()) + p.extra.len()),
                    None,
                ),
                _ => unreachable!(),
            }
        };
        Ok(Self {
            nulls: p.has_nulls.then(|| BooleanBufferBuilder::new(rows)),
            data,
            part: 0,
        })
    }

    fn fill(
        &mut self,
        p: &FlatColPlan,
        arr: &dyn Array,
        r: usize,
        max: usize,
        rem: usize,
    ) -> (usize, bool) {
        let valid = arr.is_valid(r);
        let (taken, done) = match &mut self.data {
            BufData::Null => return (0, true),
            BufData::Bool(b) => {
                b.append(valid && arr.as_boolean().value(r));
                (0, true)
            }
            BufData::Fixed(b, w) => {
                let s = valid.then(|| fixed_slice(arr, &p.dt, r, *w));
                copy_chunk(b, s, *w, rem, &mut self.part)
            }
            BufData::Bytes(offs, vals, lg) => {
                let (t, d) = match valid.then(|| byte_slice(arr, &p.dt, r)) {
                    Some(s) => copy_chunk(vals, Some(s), s.len(), rem, &mut self.part),
                    None => (0, true),
                };
                if d && *lg {
                    offs.push(vals.len() as i64);
                } else if d {
                    offs.push(vals.len() as i32);
                }
                (t, d)
            }
            BufData::Views(views, blks, cur) => {
                let (v, s) = if valid {
                    view_at(arr, &p.dt, r)
                } else {
                    (0, &[][..])
                };
                if !valid || (v as u32) <= 12 {
                    views.push(v);
                    (0, true)
                } else {
                    let n = s.len();
                    let full = |b: &MutableBuffer| {
                        b.len() > max || b.len().saturating_add(n) > max
                    };
                    if self.part == 0 && cur.as_ref().is_some_and(full) {
                        blks.push(cur.take().unwrap().into());
                    }
                    let idx = blks.len();
                    let cap = if idx == 0 {
                        p.first.unwrap()
                    } else {
                        p.extra[idx - 1]
                    };
                    let blk =
                        cur.get_or_insert_with(|| MutableBuffer::with_capacity(cap));
                    let (t, d) = copy_chunk(blk, Some(s), n, rem, &mut self.part);
                    if d {
                        views.push(make_view(s, idx as u32, (blk.len() - n) as u32));
                    }
                    (t, d)
                }
            }
        };
        if done && let Some(nb) = self.nulls.as_mut() {
            nb.append(valid);
        }
        (taken, done)
    }

    fn finish(self, dt: &DataType, rows: usize) -> Result<ArrayRef> {
        let bufs = match self.data {
            BufData::Null => return Ok(Arc::new(NullArray::new(rows))),
            BufData::Bool(mut b) => vec![b.finish().into_inner()],
            BufData::Fixed(b, _) => vec![b.into()],
            BufData::Bytes(o, v, _) => vec![o.into(), v.into()],
            BufData::Views(v, mut blks, cur) => {
                blks.extend(cur.map(Buffer::from));
                std::iter::once(v.into()).chain(blks).collect()
            }
        };
        let nulls = self.nulls.map(|mut nb| NullBuffer::new(nb.finish()));
        // SAFETY: buffers match exact planned capacities, offsets, and views from validated arrays.
        let data = unsafe {
            ArrayDataBuilder::new(dt.clone())
                .len(rows)
                .nulls(nulls)
                .buffers(bufs)
                .build_unchecked()
        };
        #[cfg(debug_assertions)]
        data.validate_full()?;
        Ok(make_array(data))
    }
}

fn copy_chunk(
    dst: &mut MutableBuffer,
    src: Option<&[u8]>,
    len: usize,
    rem: usize,
    part: &mut usize,
) -> (usize, bool) {
    let take = (len - *part).min(rem);
    match src {
        Some(s) => dst.extend_from_slice(&s[*part..*part + take]),
        None => dst.extend_zeros(take),
    }
    *part += take;
    let done = *part == len;
    if done {
        *part = 0;
    }
    (take, done)
}

fn fixed_slice<'a>(arr: &'a dyn Array, dt: &DataType, r: usize, w: usize) -> &'a [u8] {
    if matches!(dt, DataType::FixedSizeBinary(_)) {
        return arr.as_fixed_size_binary().value(r);
    }
    macro_rules! raw {
        ($t:ty) => {
            &arr.as_primitive::<$t>().values().inner().as_slice()[r * w..(r + 1) * w]
        };
    }
    downcast_primitive! { dt => (raw), _ => unreachable!() }
}

fn byte_slice<'a>(arr: &'a dyn Array, dt: &DataType, r: usize) -> &'a [u8] {
    match dt {
        DataType::Utf8 => arr.as_string::<i32>().value(r).as_bytes(),
        DataType::LargeUtf8 => arr.as_string::<i64>().value(r).as_bytes(),
        DataType::Binary => arr.as_binary::<i32>().value(r),
        DataType::LargeBinary => arr.as_binary::<i64>().value(r),
        _ => unreachable!(),
    }
}

fn view_at<'a>(arr: &'a dyn Array, dt: &DataType, r: usize) -> (u128, &'a [u8]) {
    if matches!(dt, DataType::Utf8View) {
        let a = arr.as_string_view();
        (a.views()[r], a.value(r).as_bytes())
    } else {
        let a = arr.as_binary_view();
        (a.views()[r], a.value(r))
    }
}

/// Resumable 3-stage flat compactor (`Plan -> Pre-admit -> Chunked Fill`) shared
/// by open partition-key compaction and detached pinned-row replacement.
#[derive(Default)]
pub(crate) struct FlatCompactionJob {
    num_cols: usize,
    filling: bool,
    done: bool,
    col: usize,
    row: usize,
    plans: Vec<FlatColPlan>,
    active: Option<ColBuf>,
    completed: Vec<ArrayRef>,
    max_block: usize,
}

impl FlatCompactionJob {
    pub(crate) fn new(num_cols: usize) -> Self {
        Self {
            num_cols,
            done: num_cols == 0,
            plans: Vec::with_capacity(num_cols),
            max_block: DEFAULT_MAX_VIEW_BLOCK,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn with_max_view_block_bytes(mut self, limit: usize) -> Self {
        self.max_block = limit;
        self
    }
    #[cfg(test)]
    pub(crate) fn is_mid_value(&self) -> bool {
        self.active.as_ref().is_some_and(|b| b.part > 0)
    }
    #[cfg(test)]
    pub(crate) fn is_filling(&self) -> bool {
        self.filling && !self.done
    }

    /// Advance by at most one cooperative chunk across Stage 1 (`Plan`), Stage 2
    /// (`Pre-admit` output + `extra_peak_bytes` on `memory`), and Stage 3 (`Fill`).
    pub(crate) fn advance_chunk<F: FnMut(usize, usize) -> Result<ArrayRef>>(
        &mut self,
        indices: &[(usize, usize)],
        mut column_source: F,
        memory: &MemoryReservation,
        extra_peak_bytes: usize,
        completed: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<bool> {
        if self.done {
            return Ok(true);
        }
        let (rows, mut units, mut copied) = (indices.len(), 0usize, 0usize);
        while units < BATCH && copied < COPY_CHUNK_BYTES && self.col < self.num_cols {
            if self.filling && self.active.is_none() {
                self.active = Some(ColBuf::from_plan(&self.plans[self.col], rows)?);
                (self.row, units) = (0, units + 1);
            } else if !self.filling && self.plans.len() == self.col {
                let dt = column_source(self.col, 0)?.data_type().clone();
                self.plans.push(FlatColPlan::new(dt)?);
                (self.row, units) = (0, units + 1);
            }
            let mut cached = None::<(usize, ArrayRef)>;
            while self.row < rows && units < BATCH && copied < COPY_CHUNK_BYTES {
                let (src, r) = indices[self.row];
                if cached.as_ref().is_none_or(|(s, _)| *s != src) {
                    cached = Some((src, column_source(self.col, src)?));
                }
                let arr = cached.as_ref().unwrap().1.as_ref();
                if r >= arr.len() {
                    return internal_err!("compaction row out of bounds");
                }
                if self.filling {
                    let p = &self.plans[self.col];
                    let buf = self.active.as_mut().unwrap();
                    let (b, done) =
                        buf.fill(p, arr, r, self.max_block, COPY_CHUNK_BYTES - copied);
                    copied += b;
                    self.row += usize::from(done);
                    units = units
                        .saturating_add((b * BATCH / COPY_CHUNK_BYTES).max(1))
                        .min(BATCH);
                } else {
                    self.plans[self.col].observe(arr, r, self.max_block, memory)?;
                    (self.row, units) = (self.row + 1, units + 1);
                }
            }
            if self.row == rows {
                if let Some(buf) = self.active.take() {
                    self.completed
                        .push(buf.finish(&self.plans[self.col].dt, rows)?);
                }
                (self.col, self.row) = (self.col + 1, 0);
            }
        }
        if self.col >= self.num_cols && self.filling {
            self.plans.clear();
            self.done = true;
        } else if self.col >= self.num_cols {
            let out = self
                .plans
                .iter()
                .try_fold(0, |a, p| add(a, p.planned_bytes(rows)?))?;
            let overhead = mul(self.num_cols, PER_COLUMN_FILL_OVERHEAD_BYTES)?;
            memory.try_grow(add(extra_peak_bytes, add(out, overhead)?)?)?;
            (self.col, self.row, self.filling) = (0, 0, true);
            self.completed = Vec::with_capacity(self.num_cols);
        }
        completed(units.max(1))?;
        Ok(self.done)
    }

    pub(crate) fn finish(self) -> Result<Vec<ArrayRef>> {
        if !self.done {
            return internal_err!("finish before fill completed");
        }
        Ok(self.completed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool, UnboundedMemoryPool,
    };

    fn greedy(
        cap: usize,
        pre: usize,
    ) -> Result<(Arc<dyn MemoryPool>, MemoryReservation)> {
        let p: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(cap));
        let r = MemoryConsumer::new("t").register(&p);
        r.try_grow(pre)?;
        Ok((p, r))
    }

    fn run_job(
        srcs: &[ArrayRef],
        idx: &[(usize, usize)],
        max_blk: usize,
    ) -> Result<(usize, usize, bool, ArrayRef)> {
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let res = MemoryConsumer::new("t").register(&pool);
        let mut job = FlatCompactionJob::new(1).with_max_view_block_bytes(max_blk);
        let mut get = |_, s: usize| Ok(Arc::clone(&srcs[s]));
        let (mut chunks, mut mid) = (0usize, false);
        loop {
            let fill = job.is_filling();
            let mut units = 0;
            let done = job.advance_chunk(idx, &mut get, &res, 0, &mut |u| {
                units = u;
                Ok(())
            })?;
            assert!(units <= BATCH);
            if fill {
                chunks += 1;
                mid |= job.is_mid_value();
            }
            if done {
                break;
            }
        }
        let out = job.finish()?.pop().expect("col");
        out.to_data().validate_full()?;
        Ok((res.size(), chunks, mid, out))
    }

    fn one(arr: &ArrayRef, row: usize) -> Result<(usize, ArrayRef)> {
        let (p, _, _, out) = run_job(
            std::slice::from_ref(arr),
            &[(0, row)],
            DEFAULT_MAX_VIEW_BLOCK,
        )?;
        Ok((p, out))
    }

    fn mk_bv(bufs: Vec<Buffer>) -> Result<ArrayRef> {
        let vs: Vec<_> = bufs
            .iter()
            .enumerate()
            .map(|(i, b)| make_view(b, i as u32, 0))
            .collect();
        Ok(Arc::new(BinaryViewArray::try_new(vs.into(), bufs, None)?))
    }

    fn mk_sv_pair(len: usize, fill: u8) -> Result<ArrayRef> {
        let b = Buffer::from(vec![fill; len]);
        Ok(Arc::new(StringViewArray::try_new(
            vec![make_view(&b[..len], 0, 0); 2].into(),
            vec![b],
            None,
        )?))
    }

    #[test]
    fn flat_types_nulls_slices_and_excluded_layouts() -> Result<()> {
        let (huge, sm, tiny) = (
            "X".repeat(1 << 20),
            "compact-payload-29-bytes!!!!!",
            "short",
        );
        let (sb, hb, tb) = (sm.as_bytes(), huge.as_bytes(), tiny.as_bytes());
        let sv_a: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some(tiny),
            Some(sm),
            Some(huge.as_str()),
            None,
        ]));
        let u8_a: ArrayRef =
            Arc::new(StringArray::from(vec![Some(sm), Some(&huge), None]));
        let dec_a: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(123_456), None, Some(-789)])
                .with_precision_and_scale(18, 2)?,
        );
        let fsb_a: ArrayRef = Arc::new(FixedSizeBinaryArray::try_from_iter(
            [&b"abcd"[..], &b"efgh"[..], &b"ijkl"[..]].into_iter(),
        )?);
        let sup: [(&str, ArrayRef); 12] = [
            ("null", Arc::new(NullArray::new(3))),
            ("bool", Arc::new(BooleanArray::from(vec![Some(true), None]))),
            (
                "i64",
                Arc::new(Int64Array::from(vec![Some(1), None, Some(3)])),
            ),
            ("dec128", dec_a),
            ("fsb", fsb_a.clone()),
            ("utf8", u8_a.clone()),
            (
                "lutf8",
                Arc::new(LargeStringArray::from(vec![Some(sm), Some(&huge)])),
            ),
            ("bin", Arc::new(BinaryArray::from_vec(vec![sb, hb]))),
            ("lbin", Arc::new(LargeBinaryArray::from_vec(vec![sb, hb]))),
            ("sv", sv_a.clone()),
            (
                "bv",
                Arc::new(BinaryViewArray::from_iter_values([tb, sb, hb])),
            ),
            ("fsb_sliced", fsb_a.slice(1, 2)),
        ];
        let mut flat_ok = Vec::new();
        let mut flat_cols = Vec::new();
        for (name, arr) in &sup {
            assert!(supports_flat_compaction(arr.data_type()), "{name}");
            let (p, out) = one(arr, 0)?;
            assert!(
                p >= out.get_array_memory_size()
                    && p < 4096
                    && out.as_ref() == arr.slice(0, 1).as_ref(),
                "{name}"
            );
            flat_ok.push(*name);
            flat_cols.push((*name, out));
        }
        let flat_batch = RecordBatch::try_from_iter(flat_cols)?;
        assert_eq!(
            flat_batch_memory_bytes(&flat_batch)?,
            datafusion::common::utils::memory::RecordBatchMemoryCounter::new()
                .count_batch_with_array_overhead(&flat_batch)
        );

        let src_ptr = sv_a.as_string_view().data_buffers()[0].as_ptr();
        let (p_sv, _, _, sv_out) = run_job(
            std::slice::from_ref(&sv_a),
            &[(0, 0), (0, 1), (0, 3)],
            DEFAULT_MAX_VIEW_BLOCK,
        )?;
        let t = sv_out.as_string_view();
        let p4 = "V".repeat(4 << 20);
        let vsv = StringViewArray::from(vec![p4.as_str()]);
        let n1 = Some(NullBuffer::new_null(1));
        let nsv: ArrayRef = Arc::new(StringViewArray::try_new(
            vsv.views().clone(),
            vsv.data_buffers().to_vec(),
            n1.clone(),
        )?);
        let (p_nsv, o_nsv) = one(&nsv, 0)?;
        let nu: ArrayRef = Arc::new(StringArray::try_new(
            OffsetBuffer::new(vec![0i32, p4.len() as i32].into()),
            Buffer::from(p4.as_bytes()),
            n1,
        )?);
        let (p_nu, o_nu) = one(&nu, 0)?;

        let f = Arc::new(Field::new("item", DataType::Int32, true));
        let i32a: ArrayRef = Arc::new(Int32Array::from(vec![1, 2]));
        let off = OffsetBuffer::new(vec![0i32, 2].into());
        let ent = StructArray::try_new(
            Fields::from(vec![
                Field::new("k", DataType::Int32, false),
                Field::new("v", DataType::Int32, true),
            ]),
            vec![i32a.clone(), i32a.clone()],
            None,
        )?;
        let ef = Arc::new(Field::new("e", ent.data_type().clone(), false));
        let dict = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![Some(0), None]),
            u8_a.clone(),
        )?;
        let ree = RunArray::<Int32Type>::try_new(
            &Int32Array::from(vec![2]),
            u8_a.slice(0, 1).as_ref(),
        )?;
        let ex: [(&str, ArrayRef); 7] = [
            (
                "List",
                Arc::new(ListArray::try_new(
                    f.clone(),
                    off.clone(),
                    i32a.clone(),
                    None,
                )?),
            ),
            (
                "FixedSizeList",
                Arc::new(FixedSizeListArray::try_new(
                    f.clone(),
                    2,
                    i32a.clone(),
                    None,
                )?),
            ),
            (
                "Struct",
                Arc::new(StructArray::try_new(
                    vec![f.clone()].into(),
                    vec![i32a.clone()],
                    None,
                )?),
            ),
            (
                "Map",
                Arc::new(MapArray::try_new(ef, off, ent, None, false)?),
            ),
            (
                "ListView",
                Arc::new(ListViewArray::try_new(
                    f,
                    vec![0].into(),
                    vec![2].into(),
                    i32a,
                    None,
                )?),
            ),
            ("Dictionary", Arc::new(dict)),
            ("RunEndEncoded", Arc::new(ree)),
        ];
        let mut ex_ok = Vec::new();
        for (name, arr) in &ex {
            assert!(
                !supports_flat_compaction(arr.data_type()) && one(arr, 0).is_err(),
                "{name}"
            );
            ex_ok.push(*name);
        }

        let shared_blk = Buffer::from(b"non-inline-source-buffer-000".as_slice());
        let many_buf_sv: ArrayRef = Arc::new(StringViewArray::try_new(
            ScalarBuffer::from(vec![
                make_view(b"inline_ok", 0, 0),
                make_view(b"non-inline-source-buffer-000", 16_383, 0),
            ]),
            vec![shared_blk; 16_384],
            None,
        )?);
        let (mb_pool, mb_res) = greedy(4096, plan_storage_bytes(1)?)?;
        let mut mb_job = FlatCompactionJob::new(1);
        let mut mb_get = |_, _| Ok(Arc::clone(&many_buf_sv));
        while !mb_job.advance_chunk(
            &[(0, 0)],
            &mut mb_get,
            &mb_res,
            0,
            &mut |_| Ok(()),
        )? {}
        let mb_adm = mb_res.size();
        let mb_out = mb_job.finish()?.pop().expect("col");
        let mb_sv = mb_out.as_string_view();
        let mb_inline_ok = mb_sv.value(0) == "inline_ok"
            && mb_sv.data_buffers().is_empty()
            && mb_adm < 1024;
        drop((mb_out, mb_res));
        assert_eq!(mb_pool.reserved(), 0);
        let (mb_non_adm, mb_non_out) = one(&many_buf_sv, 1)?;
        let mb_non_sv = mb_non_out.as_string_view();
        let mb_non_ok = mb_non_sv.value(0) == "non-inline-source-buffer-000"
            && mb_non_sv.data_buffers().len() == 1
            && mb_non_adm < 1024;

        let (nv, nv0) = (o_nsv.as_string_view(), o_nu.as_string::<i32>());
        let tr = [
            format!("flat_supported({}) => {}", flat_ok.len(), flat_ok.join(",")),
            format!(
                "utf8_1mib => admitted>=1mib={}",
                one(&u8_a, 1)?.0 >= (1 << 20)
            ),
            format!(
                "sv_detach => detached={} compact={} rows=({},{},null={},view0={})",
                t.data_buffers()[0].as_ptr() != src_ptr,
                p_sv >= sv_out.get_array_memory_size() && p_sv < 4096,
                t.value(0),
                t.value(1),
                t.is_null(2),
                t.views()[2] == 0
            ),
            format!(
                "null_utf8view_4mib => null={} bufs={} view0={} admitted<1024={}",
                o_nsv.is_null(0),
                nv.data_buffers().len(),
                nv.views()[0] == 0,
                p_nsv < 1024
            ),
            format!(
                "null_utf8_4mib => null={} bytes={} admitted<1024={}",
                o_nu.is_null(0),
                nv0.value_data().len(),
                p_nu < 1024
            ),
            format!(
                "sv_16k_src_bufs => inline_zero_scratch={mb_inline_ok} non_inline_1buf={mb_non_ok}"
            ),
            format!("excluded_rejected({}) => {}", ex_ok.len(), ex_ok.join(",")),
        ];
        assert_eq!(
            tr.join("\n"),
            "\
flat_supported(12) => null,bool,i64,dec128,fsb,utf8,lutf8,bin,lbin,sv,bv,fsb_sliced
utf8_1mib => admitted>=1mib=true
sv_detach => detached=true compact=true rows=(short,compact-payload-29-bytes!!!!!,null=true,view0=true)
null_utf8view_4mib => null=true bufs=0 view0=true admitted<1024=true
null_utf8_4mib => null=true bytes=0 admitted<1024=true
sv_16k_src_bufs => inline_zero_scratch=true non_inline_1buf=true
excluded_rejected(7) => List,FixedSizeList,Struct,Map,ListView,Dictionary,RunEndEncoded"
        );
        Ok(())
    }

    #[test]
    fn wide_chunked_copy_rollover_dedicated_block_and_extra_blocks_admission()
    -> Result<()> {
        const BOUNDARY: usize = (2 << 20) - 1;
        let mut tr = Vec::new();

        // 1. Wide flat values copy in <= 64 KiB chunks and cancel cleanly mid-value.
        let fsb_w = 1usize << 20;
        let fsb_v: Vec<Vec<u8>> = (0..2u8).map(|i| vec![0x10 + i; fsb_w]).collect();
        let fsb: ArrayRef = Arc::new(FixedSizeBinaryArray::try_from_iter(
            fsb_v.iter().map(Vec::as_slice),
        )?);
        let big = "S".repeat(2 << 20);
        let u8a: ArrayRef = Arc::new(StringArray::from(vec![
            Some("short"),
            None,
            Some(big.as_str()),
            Some("tail"),
        ]));
        let sva: ArrayRef = Arc::new(StringViewArray::from(vec![
            None,
            Some("inline"),
            Some(big.as_str()),
            Some("trailing-non-inline-value"),
        ]));
        let idx4 = &[(0, 0), (0, 1), (0, 2), (0, 3)][..];
        for (lbl, arr, idx, min_b) in [
            ("wide/fsb_2x1mib", &fsb, &[(0, 0), (0, 1)][..], 2 * fsb_w),
            ("wide/utf8_2mib", &u8a, idx4, 2 << 20),
            ("wide/utf8view_2mib", &sva, idx4, 2 << 20),
        ] {
            let (adm, ch, mid, out) =
                run_job(std::slice::from_ref(arr), idx, DEFAULT_MAX_VIEW_BLOCK)?;
            let (pool, res) = greedy(16 << 20, plan_storage_bytes(1)?)?;
            let mut job = FlatCompactionJob::new(1);
            let mut get = |_, _| Ok(Arc::clone(arr));
            let (mut hit, mut live) = (false, false);
            while !job.advance_chunk(idx, &mut get, &res, 0, &mut |_| Ok(()))? {
                if job.is_mid_value() {
                    (hit, live) = (true, pool.reserved() >= min_b);
                    break;
                }
            }
            drop((job, res));
            tr.push(format!(
                "{lbl} => chunks>=min={} mid={mid} eq={} adm_ok={} cancel_mid={hit} live_ok={live} post_drop={}",
                ch >= min_b / COPY_CHUNK_BYTES,
                out.as_ref() == arr.as_ref(),
                adm >= out.get_buffer_memory_size(),
                pool.reserved()
            ));
        }

        // 2. Two-value rollover vs fit, plus 2 MiB dedicated block (> BOUNDARY, offset 0, >= 32 chunks).
        for (lbl, len, fill, exp_bufs) in [
            ("rollover", (1 << 20) + 1, b'A', 2usize),
            ("fit_single", (1 << 20) - 1, b'B', 1usize),
        ] {
            let (p, _, _, out) =
                run_job(&[mk_sv_pair(len, fill)?], &[(0, 0), (0, 1)], BOUNDARY)?;
            let s = out.as_string_view();
            let bs = s.data_buffers();
            let cap_ok = if exp_bufs == 2 {
                bs[0].capacity() == padded(len)? && bs[1].capacity() == padded(len)?
            } else {
                bs[0].capacity() == padded(2 * len)?
            };
            tr.push(format!(
                "{lbl} => bufs={} cap_ok={cap_ok} adm_ok={}",
                bs.len(),
                p >= out.get_buffer_memory_size()
            ));
        }

        let big_len = 2usize << 20;
        let mut big_b = vec![0x5Au8; big_len];
        big_b[0..4].copy_from_slice(b"HEAD");
        big_b[big_len - 4..].copy_from_slice(b"TAIL");
        let tail = b"small-non-inline-after-dedicated-block";
        let ded_arr = mk_bv(vec![
            Buffer::from(big_b.clone()),
            Buffer::from(tail.as_slice()),
        ])?;
        let (pd, ch, _, od) = run_job(&[ded_arr], &[(0, 0), (0, 1)], BOUNDARY)?;
        let ob = od.as_binary_view();
        tr.push(format!(
            "dedicated_2mib => chunks>=32={} bufs={} cap0_ok={} off0={} vals_ok={} adm_ok={}",
            ch >= big_len / COPY_CHUNK_BYTES,
            ob.data_buffers().len(),
            ob.data_buffers()[0].capacity() == padded(big_len)?,
            (ob.views()[0] >> 96) as u32,
            ob.value(0) == big_b.as_slice() && ob.value(1) == tail.as_slice(),
            pd >= od.get_buffer_memory_size()
        ));

        // 3. Stage 2 & extra_blocks pre-admission: deny, mid-plan cancel, and full 16 MiB success.
        let p20 = b"twenty-byte-payload!";
        let sv: ArrayRef = Arc::new(StringViewArray::try_new(
            vec![make_view(p20, 0, 0)].into(),
            vec![Buffer::from(p20.as_slice())],
            None,
        )?);
        let bv = mk_bv(vec![Buffer::from([0xA5u8; 40].as_slice())])?;
        let idx = vec![(0, 0); 16_384];
        for (lbl, cols, cap, max_b, src, ix, stop1) in [
            (
                "stage2_deny",
                16,
                plan_storage_bytes(16)?,
                DEFAULT_MAX_VIEW_BLOCK,
                &sv,
                &[(0, 0)][..],
                false,
            ),
            ("extra_deny_64k", 1, 64 * 1024, 64, &bv, &idx[..], false),
            ("extra_cancel", 1, 1 << 20, 64, &bv, &idx[..], true),
            ("extra_ok_16m", 1, 16 << 20, 64, &bv, &idx[..], false),
        ] {
            let (pool, res) = greedy(cap, plan_storage_bytes(cols)?)?;
            let mut job = FlatCompactionJob::new(cols).with_max_view_block_bytes(max_b);
            let mut get = |_, _| Ok(Arc::clone(src));
            let (mut within, mut cap_after) = (true, 0usize);
            let line = loop {
                match job.advance_chunk(ix, &mut get, &res, 0, &mut |_| Ok(())) {
                    Ok(true) => {
                        let adm = res.size();
                        let out = job.finish()?.pop().expect("col");
                        out.to_data().validate_full()?;
                        let ob = out.as_binary_view();
                        let s = format!(
                            "{lbl} => extra_cap={cap_after} len={} bufs={} adm_ok={}",
                            ob.len(),
                            ob.data_buffers().len(),
                            adm >= out.get_buffer_memory_size()
                        );
                        drop((out, res));
                        break format!("{s} post_drop={}", pool.reserved());
                    }
                    Ok(false) => {
                        within &= pool.reserved() <= cap;
                        if job.is_filling() && cap_after == 0 {
                            cap_after = job.plans[0].extra.capacity();
                        }
                        if stop1 {
                            let ok =
                                job.plans[0].extra.capacity() > 0 && !job.is_filling();
                            drop((job, res));
                            break format!(
                                "{lbl} => mid_plan={ok} post_drop={}",
                                pool.reserved()
                            );
                        }
                    }
                    Err(e) => {
                        let oom = matches!(e, DataFusionError::ResourcesExhausted(_));
                        let ec = job.plans[0].extra.capacity();
                        let az = job.plans.iter().all(|p| p.extra.capacity() == 0);
                        drop((job, res));
                        break format!(
                            "{lbl} => within={within} oom={oom} extra_cap={ec} all_zero={az} post_drop={}",
                            pool.reserved()
                        );
                    }
                }
            };
            tr.push(line);
        }

        assert_eq!(
            tr.join("\n"),
            "\
wide/fsb_2x1mib => chunks>=min=true mid=true eq=true adm_ok=true cancel_mid=true live_ok=true post_drop=0
wide/utf8_2mib => chunks>=min=true mid=true eq=true adm_ok=true cancel_mid=true live_ok=true post_drop=0
wide/utf8view_2mib => chunks>=min=true mid=true eq=true adm_ok=true cancel_mid=true live_ok=true post_drop=0
rollover => bufs=2 cap_ok=true adm_ok=true
fit_single => bufs=1 cap_ok=true adm_ok=true
dedicated_2mib => chunks>=32=true bufs=2 cap0_ok=true off0=0 vals_ok=true adm_ok=true
stage2_deny => within=true oom=true extra_cap=0 all_zero=true post_drop=0
extra_deny_64k => within=true oom=true extra_cap=4096 all_zero=false post_drop=0
extra_cancel => mid_plan=true post_drop=0
extra_ok_16m => extra_cap=16384 len=16384 bufs=16384 adm_ok=true post_drop=0"
        );
        Ok(())
    }
}
