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

#![cfg(feature = "sql")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::task::Poll;

use datafusion::arrow::buffer::{Buffer, NullBuffer, OffsetBuffer};
use datafusion::arrow::{array::*, datatypes::*};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result};
use datafusion::datasource::MemTable;
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryPool, MemoryReservation,
};
use datafusion::execution::{SessionStateBuilder, runtime_env::RuntimeEnvBuilder};
use datafusion::physical_plan::{ExecutionPlan, collect, execute_stream};
use datafusion::prelude::{SessionConfig, SessionContext, col};
use datafusion_match_recognize::{MatchRecognizeConfig, new_match_recognize_context};
use futures::StreamExt;

const LARGE_ALLOC_THRESHOLD: usize = 1 << 20;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static LARGE_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
    static PEAK_LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
    static FILL_BASE_LIVE: Cell<isize> = const { Cell::new(0) };
    static FILL_PEAK_DELTA: Cell<isize> = const { Cell::new(0) };
    static TRACK_FILL_DELTA: Cell<bool> = const { Cell::new(false) };
}

struct CountingSystemAlloc;

#[global_allocator]
static GLOBAL_ALLOC: CountingSystemAlloc = CountingSystemAlloc;

fn record_live(live: isize) {
    LIVE_BYTES.set(live);
    if live > PEAK_LIVE_BYTES.get() {
        PEAK_LIVE_BYTES.set(live);
    }
    if TRACK_FILL_DELTA.get() {
        let delta = live.saturating_sub(FILL_BASE_LIVE.get());
        if delta > FILL_PEAK_DELTA.get() {
            FILL_PEAK_DELTA.set(delta);
        }
    }
}

fn on_alloc(size: usize) {
    if TRACK_ALLOCS.get() {
        if size >= LARGE_ALLOC_THRESHOLD {
            LARGE_ALLOC_COUNT.set(LARGE_ALLOC_COUNT.get() + 1);
        }
        record_live(LIVE_BYTES.get().saturating_add(size as isize));
    }
}

fn on_dealloc(size: usize) {
    if TRACK_ALLOCS.get() {
        LIVE_BYTES.set(LIVE_BYTES.get().saturating_sub(size as isize));
    }
}

unsafe impl GlobalAlloc for CountingSystemAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        on_alloc(l.size());
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        on_dealloc(l.size());
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        on_alloc(l.size());
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if TRACK_ALLOCS.get() {
            if n >= LARGE_ALLOC_THRESHOLD {
                LARGE_ALLOC_COUNT.set(LARGE_ALLOC_COUNT.get() + 1);
            }
            record_live(
                LIVE_BYTES
                    .get()
                    .saturating_add(n as isize - l.size() as isize),
            );
        }
        unsafe { System.realloc(p, l, n) }
    }
}

struct LargeAllocGuard;
impl LargeAllocGuard {
    fn start() -> Self {
        LARGE_ALLOC_COUNT.set(0);
        LIVE_BYTES.set(0);
        PEAK_LIVE_BYTES.set(0);
        FILL_BASE_LIVE.set(0);
        FILL_PEAK_DELTA.set(0);
        TRACK_FILL_DELTA.set(false);
        TRACK_ALLOCS.set(true);
        Self
    }
    fn count(&self) -> usize {
        LARGE_ALLOC_COUNT.get()
    }
    fn peak_live(&self) -> usize {
        PEAK_LIVE_BYTES.get().max(0) as usize
    }
    fn fill_peak_delta(&self) -> usize {
        FILL_PEAK_DELTA.get().max(0) as usize
    }
}
impl Drop for LargeAllocGuard {
    fn drop(&mut self) {
        TRACK_FILL_DELTA.set(false);
        TRACK_ALLOCS.set(false);
    }
}

#[derive(Debug)]
struct SpyPool {
    inner: GreedyMemoryPool,
    watch_threshold: usize,
    last_grant: std::sync::atomic::AtomicUsize,
    last_denied: std::sync::atomic::AtomicUsize,
}

impl SpyPool {
    fn new(cap: usize, watch_threshold: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: GreedyMemoryPool::new(cap),
            watch_threshold,
            last_grant: std::sync::atomic::AtomicUsize::new(0),
            last_denied: std::sync::atomic::AtomicUsize::new(0),
        })
    }
}

impl std::fmt::Display for SpyPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpyPool({})", self.inner)
    }
}

impl MemoryPool for SpyPool {
    fn name(&self) -> &str {
        "SpyPool"
    }
    fn grow(&self, r: &MemoryReservation, additional: usize) {
        self.inner.grow(r, additional);
    }
    fn shrink(&self, r: &MemoryReservation, shrink: usize) {
        TRACK_FILL_DELTA.set(false);
        self.inner.shrink(r, shrink);
    }
    fn try_grow(&self, r: &MemoryReservation, additional: usize) -> Result<()> {
        if TRACK_FILL_DELTA.get() {
            TRACK_FILL_DELTA.set(false);
        }
        match self.inner.try_grow(r, additional) {
            Ok(()) => {
                if self.watch_threshold > 0 && additional >= self.watch_threshold {
                    self.last_grant
                        .store(additional, std::sync::atomic::Ordering::Relaxed);
                    FILL_BASE_LIVE.set(LIVE_BYTES.get());
                    FILL_PEAK_DELTA.set(0);
                    TRACK_FILL_DELTA.set(true);
                }
                Ok(())
            }
            Err(e) => {
                self.last_denied
                    .store(additional, std::sync::atomic::Ordering::Relaxed);
                Err(e)
            }
        }
    }
    fn reserved(&self) -> usize {
        self.inner.reserved()
    }
    fn memory_limit(&self) -> datafusion::execution::memory_pool::MemoryLimit {
        self.inner.memory_limit()
    }
}

type Replay = (usize, usize, usize); // (batches, prepared_rows, floor_advances)

fn i64s(it: impl IntoIterator<Item = i64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(it))
}

fn flat_sv(vals: &[&str], pad: Option<&str>) -> ArrayRef {
    let mut sv = StringViewBuilder::new();
    for &s in vals.iter().chain(pad.iter()) {
        sv.append_value(s);
    }
    Arc::new(sv.finish().slice(0, vals.len()))
}

fn null_view_4mib(fill: char) -> Result<ArrayRef> {
    let mut b = StringViewBuilder::new();
    b.append_value(fill.to_string().repeat(4 << 20));
    let v = b.finish();
    Ok(Arc::new(StringViewArray::try_new(
        v.views().clone(),
        v.data_buffers().to_vec(),
        Some(NullBuffer::new_null(1)),
    )?))
}

fn null_utf8_4mib(fill: char) -> Result<ArrayRef> {
    let p = fill.to_string().repeat(4 << 20);
    let off = OffsetBuffer::new(vec![0i32, p.len() as i32].into());
    Ok(Arc::new(StringArray::try_new(
        off,
        Buffer::from(p.as_bytes()),
        Some(NullBuffer::new_null(1)),
    )?))
}

fn mk_1row(col_name: &str, n: i64, arr: &ArrayRef) -> Result<Vec<RecordBatch>> {
    (0..n)
        .map(|i| {
            let v = if i + 1 == n { 2 } else { 1 };
            Ok(RecordBatch::try_from_iter([
                (col_name, Arc::clone(arr)),
                ("ts", i64s([i])),
                ("v", i64s([v])),
            ])?)
        })
        .collect()
}

fn non_flat_arrays() -> Result<Vec<(&'static str, ArrayRef)>> {
    let it = Arc::new(Field::new("item", DataType::Int64, false));
    let off = OffsetBuffer::new(vec![0i32, 1].into());
    let f = |n, dt, nu| Field::new(n, dt, nu);
    let n1 = Some(NullBuffer::new_null(1));
    let inner: ArrayRef = Arc::new(StructArray::try_new(
        Fields::from(vec![f("x", DataType::Null, false)]),
        vec![Arc::new(NullArray::new(1)) as ArrayRef],
        n1.clone(),
    )?);
    let nested_null: ArrayRef = Arc::new(StructArray::try_new(
        Fields::from(vec![f("inner", inner.data_type().clone(), false)]),
        vec![inner],
        n1,
    )?);
    nested_null.to_data().validate_full()?;
    let list = ListArray::try_new(it, off, i64s([7]), None)?;
    Ok(vec![
        ("List", Arc::new(list)),
        ("Struct->Struct->Null", nested_null),
    ])
}

fn wide_flat_sv_batches(
    num_cols: usize,
    rows: i64,
) -> Result<(Vec<RecordBatch>, Vec<String>)> {
    let payload = b"twenty-byte-payload!";
    let shared: ArrayRef = Arc::new(StringViewArray::try_new(
        vec![make_view(payload, 0, 0)].into(),
        vec![Buffer::from(payload.as_slice())],
        None,
    )?);
    let names: Vec<String> = (0..num_cols).map(|i| format!("k{i}")).collect();
    let mut fields: Vec<Field> = names
        .iter()
        .map(|n| Field::new(n, DataType::Utf8View, false))
        .collect();
    fields.push(Field::new("ts", DataType::Int64, false));
    fields.push(Field::new("v", DataType::Int64, false));
    let schema = Arc::new(Schema::new(fields));
    let batches = (0..rows)
        .map(|i| {
            let mut cols = Vec::with_capacity(num_cols + 2);
            for _ in 0..num_cols {
                cols.push(Arc::clone(&shared));
            }
            cols.push(i64s([i]));
            cols.push(i64s([1 + i64::from(i + 1 == rows)]));
            Ok(RecordBatch::try_new(Arc::clone(&schema), cols)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((batches, names))
}

fn ctx_with_pool(
    off: bool,
    bs: &[RecordBatch],
    sort: &[&str],
    pool: Option<Arc<dyn MemoryPool>>,
) -> Result<SessionContext> {
    let mut mr = MatchRecognizeConfig::default();
    mr.diagnostics.disable_replay_free_advance = off;
    let rows = bs[0].num_rows();
    let mut cfg = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(if rows == 0 { 256 } else { rows });
    cfg.options_mut().extensions.insert(mr);
    let mut st = SessionStateBuilder::new()
        .with_default_features()
        .with_config(cfg);
    if let Some(p) = pool {
        let rt = RuntimeEnvBuilder::new().with_memory_pool(p).build_arc()?;
        st = st.with_runtime_env(rt);
    }
    let ctx = new_match_recognize_context(st)?;
    let mut t = MemTable::try_new(bs[0].schema(), vec![bs.to_vec()])?;
    if !sort.is_empty() {
        t = t.with_sort_order(vec![
            sort.iter().map(|c| col(*c).sort(true, false)).collect(),
        ]);
    }
    ctx.register_table("t", Arc::new(t))?;
    Ok(ctx)
}

fn ctx_for(
    off: bool,
    bs: &[RecordBatch],
    sort: &[&str],
    cap: usize,
) -> Result<(SessionContext, Option<Arc<dyn MemoryPool>>)> {
    let pool =
        (cap > 0).then(|| Arc::new(GreedyMemoryPool::new(cap)) as Arc<dyn MemoryPool>);
    let ctx = ctx_with_pool(off, bs, sort, pool.clone())?;
    Ok((ctx, pool))
}

fn metrics(plan: &Arc<dyn ExecutionPlan>) -> Replay {
    let mut r = (0, 0, 0);
    let _ = plan.apply(|n| {
        if let Some(m) = n.metrics() {
            let g = |k| m.sum_by_name(k).map_or(0, |v| v.as_usize());
            r.0 += g("replay_batches");
            r.1 += g("replay_prepared_rows");
            r.2 += g("replay_floor_advances");
        }
        Ok(TreeNodeRecursion::Continue)
    });
    r
}

fn replay_tag(m: Replay) -> String {
    let fl = if m.2 > 0 { ">0" } else { "0" };
    format!("replay={}/{} floor={fl}", m.0, m.1)
}

fn err_tag<T>(res: &Result<T>) -> &'static str {
    match res {
        Ok(_) => "ok",
        Err(DataFusionError::ResourcesExhausted(_)) => "ResourcesExhausted",
        Err(_) => "other_err",
    }
}

fn rows_i64(res: &[RecordBatch]) -> Vec<Vec<i64>> {
    res.iter()
        .flat_map(|b| {
            let cs: Vec<_> = (0..b.num_columns())
                .map(|c| b.column(c).as_primitive::<Int64Type>())
                .collect();
            (0..b.num_rows()).map(move |i| cs.iter().map(|c| c.value(i)).collect())
        })
        .collect()
}

async fn run_raw(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    off: bool,
) -> Result<(Vec<RecordBatch>, Replay)> {
    let (ctx, pool) = ctx_for(off, bs, sort, cap)?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let res = collect(plan.clone(), ctx.task_ctx()).await;
    let m = metrics(&plan);
    drop(plan);
    if let Some(p) = &pool {
        assert_eq!(p.reserved(), 0, "pool leaked bytes");
    }
    Ok((res?, m))
}

async fn run(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    off: bool,
) -> Result<(Vec<Vec<i64>>, Replay)> {
    let (res, m) = run_raw(bs, sort, sql, cap, off).await?;
    Ok((rows_i64(&res), m))
}

async fn run_guarded(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
) -> Result<(Result<Vec<RecordBatch>>, Replay, usize, usize)> {
    let (ctx, pool) = ctx_for(false, bs, sort, cap)?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let g = LargeAllocGuard::start();
    let res = collect(plan.clone(), ctx.task_ctx()).await;
    let la = g.count();
    drop(g);
    let m = metrics(&plan);
    drop(plan);
    Ok((res, m, la, pool.map_or(0, |p| p.reserved())))
}

async fn run_spied(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    watch_threshold: usize,
) -> Result<(
    Result<Vec<RecordBatch>>,
    Replay,
    usize,
    usize,
    usize,
    usize,
    usize,
)> {
    let spy = SpyPool::new(cap, watch_threshold);
    let ctx = ctx_with_pool(false, bs, sort, Some(spy.clone()))?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let g = LargeAllocGuard::start();
    let res = collect(plan.clone(), ctx.task_ctx()).await;
    let (peak, fill_delta) = (g.peak_live(), g.fill_peak_delta());
    drop(g);
    let m = metrics(&plan);
    drop(plan);
    let grant = spy.last_grant.load(std::sync::atomic::Ordering::Relaxed);
    let denied = spy.last_denied.load(std::sync::atomic::Ordering::Relaxed);
    Ok((res, m, peak, fill_delta, grant, denied, spy.reserved()))
}

async fn poll_once_and_cancel(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
) -> Result<usize> {
    let (ctx, pool) = ctx_for(false, bs, sort, cap)?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let mut s = execute_stream(plan.clone(), ctx.task_ctx())?;
    let _ = futures::future::poll_fn(|cx| Poll::Ready(s.poll_next_unpin(cx))).await;
    drop((s, plan));
    Ok(pool.unwrap().reserved())
}

fn mk3(rs: impl IntoIterator<Item = (i64, i64)>, ch: usize) -> Result<Vec<RecordBatch>> {
    let v: Vec<_> = rs.into_iter().collect();
    v.chunks(ch)
        .enumerate()
        .map(|(b, c)| {
            Ok(RecordBatch::try_from_iter([
                ("ts", i64s((b * ch..b * ch + c.len()).map(|i| i as i64))),
                ("v", i64s(c.iter().map(|x| x.0))),
                ("flag", i64s(c.iter().map(|x| x.1))),
            ])?)
        })
        .collect()
}

fn sql_mr(part: &str, sel: &str, msr: &str, pat: &str, def: &str) -> String {
    format!(
        "SELECT {sel} FROM t MATCH_RECOGNIZE ({part}ORDER BY ts MEASURES {msr} \
         ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN ({pat}) DEFINE {def})"
    )
}

#[tokio::test]
async fn bounded_memory_and_zero_replay_on_static_lane_patterns() -> Result<()> {
    const N: usize = 512 * 256;
    const POOL: usize = 512 * 1024;
    let m3 = "MATCH_NUMBER() AS mn, COUNT(*) AS ca, COUNT(A.*) AS cb";
    let m4 = "MATCH_NUMBER() AS mn, COUNT(*) AS ca, COUNT(A.*) AS cb, COUNT(B.*) AS cc";
    let d_ab = "A AS v = 1, B AS v = 2";
    let ab = sql_mr("", "mn, ca, cb", m3, "A+ B", d_ab);
    let ov = sql_mr("", "mn, ca, cb", m3, "A+ B", "A AS v >= 1, B AS v = 2");
    let anc = sql_mr("", "mn, ca, cb", m3, "^ (A+ B | A)", d_ab);
    let imp = sql_mr(
        "",
        "mn, ca, cb, cc",
        m4,
        "A+ B+ C",
        "A AS v >= 50, B AS v >= 100 AND v <= 250, C AS v >= 180 AND flag = 1",
    );
    let abs = mk3((0..N).map(|_| (1, 0)), 256)?;
    let late = mk3((0..N).map(|i| (1 + i64::from(i + 1 == N), 0)), 256)?;
    let per = mk3(
        (0..N).map(|i| (1 + i64::from((i + 1) % 32768 == 0), 0)),
        256,
    )?;
    let ov_bs = mk3(
        (0..N).map(|i| (if i == 1 { 2 } else { i64::from(i + 1 != N) }, 0)),
        256,
    )?;
    let anc_bs = mk3((0..N).map(|i| (i64::from(i + 1 != N), 0)), 256)?;
    let imp_bs = mk3(
        (0..N).map(|i| {
            let e = i + 1 == N;
            (
                if e {
                    200
                } else {
                    75 + 75 * i64::from(i % 2 == 0)
                },
                i64::from(e),
            )
        }),
        256,
    )?;
    let mut tr = Vec::new();
    for (lbl, sql, bs) in [
        ("disjoint_absent", &ab, &abs),
        ("disjoint_late", &ab, &late),
        ("disjoint_periodic", &ab, &per),
        ("overlap_post_accept", &ov, &ov_bs),
        ("mandatory_start_anchor", &anc, &anc_bs),
        ("adjacent_implies", &imp, &imp_bs),
    ] {
        let (rows, m) = run(bs, &["ts"], sql, POOL, false).await?;
        tr.push(format!("{lbl} => rows={rows:?} {}", replay_tag(m)));
    }
    let oom = err_tag(&run(&abs, &["ts"], &ab, POOL, true).await);
    let res = poll_once_and_cancel(&abs, &["ts"], &ab, POOL).await?;
    tr.push(format!("disabled_control => err={oom}"));
    tr.push(format!("early_cancel => post_reserved={res}"));
    assert_eq!(
        tr.join("\n"),
        "\
disjoint_absent => rows=[] replay=0/0 floor=>0
disjoint_late => rows=[[1, 131072, 131071]] replay=0/0 floor=>0
disjoint_periodic => rows=[[1, 32768, 32767], [2, 32768, 32767], [3, 32768, 32767], [4, 32768, 32767]] replay=0/0 floor=>0
overlap_post_accept => rows=[[1, 2, 1]] replay=0/0 floor=>0
mandatory_start_anchor => rows=[[1, 1, 1]] replay=0/0 floor=>0
adjacent_implies => rows=[[1, 131072, 131070, 1]] replay=0/0 floor=>0
disabled_control => err=ResourcesExhausted
early_cancel => post_reserved=0"
    );
    Ok(())
}

#[tokio::test]
async fn open_key_compaction_admission_and_layout_gates() -> Result<()> {
    {
        let probe = LargeAllocGuard::start();
        let buf = Vec::<u8>::with_capacity(2 << 20);
        assert!(probe.count() >= 1);
        drop(buf);
    }
    let mk_sv = |rs: &[(&str, i64, i64)], pad: Option<&str>| -> Result<RecordBatch> {
        let ks = flat_sv(&rs.iter().map(|r| r.0).collect::<Vec<_>>(), pad);
        let ts = i64s(rs.iter().map(|r| r.1));
        let vs = i64s(rs.iter().map(|r| r.2));
        Ok(RecordBatch::try_from_iter([
            ("ks", ks),
            ("ts", ts),
            ("v", vs),
        ])?)
    };
    let d_ab = "A AS v = 1, B AS v = 2";
    let base_sql = sql_mr(
        "PARTITION BY ks ",
        "mn, cnt",
        "MATCH_NUMBER() AS mn, COUNT(*) AS cnt",
        "A+ B",
        d_ab,
    );
    let ord_sql = format!("{base_sql} ORDER BY cnt, mn");
    let key_sql = sql_mr(
        "PARTITION BY s ",
        "cnt",
        "COUNT(*) AS cnt",
        "A+ C",
        "A AS v = 1, C AS v = 2",
    );
    let gated_sql = sql_mr("PARTITION BY k ", "cnt", "COUNT(*) AS cnt", "A+ B", d_ab);
    let mut tr = Vec::new();

    // Small-slice tight pool (>16 MiB flat Utf8View buffers in 2 MiB) vs disabled OOM.
    let (pad, key) = ("Z".repeat(256 * 1024), "compact-flat-key-29-bytes!!!!");
    let big: Vec<_> = (0..64usize)
        .map(|b| {
            let r: Vec<_> = (b * 32..(b + 1) * 32)
                .map(|i| (key, i as i64, 1 + i64::from(i + 1 == 2048)))
                .collect();
            mk_sv(&r, Some(&pad))
        })
        .collect::<Result<_>>()?;
    let (rows, m) = run(&big, &["ks", "ts"], &base_sql, 2 << 20, false).await?;
    let oom = err_tag(&run(&big, &["ks", "ts"], &base_sql, 2 << 20, true).await);
    tr.push(format!(
        "small_slice@2mib => rows={rows:?} {} off={oom}",
        replay_tag(m)
    ));

    let mut mix_rows = Vec::new();
    let p2: &[i64] = &[1, 1, 1, 1, 1, 1, 1, 2, 1, 2];
    for (k, vs) in [("p1", &[1, 2][..]), ("p2", p2), ("p3", &[1, 2])] {
        mix_rows.extend(vs.iter().enumerate().map(|(i, &v)| (k, i as i64, v)));
    }
    let mix: Vec<_> = mix_rows
        .chunks(4)
        .map(|c| mk_sv(c, None))
        .collect::<Result<_>>()?;
    for (lbl, sort) in [("multi_sorted", &["ks", "ts"][..]), ("multi_unsorted", &[])] {
        let (rows, m) = run(&mix, sort, &ord_sql, 0, false).await?;
        tr.push(format!("{lbl} => rows={rows:?} replay={}/{}", m.0, m.1));
    }

    // 4 MiB key pre-admission (6 MiB deny / 14 MiB pass) + NULL compact keys at 6 MiB.
    let wk = "K".repeat(4 << 20);
    let wide_bs = mk_1row(
        "s",
        8,
        &(Arc::new(StringArray::from(vec![wk.as_str()])) as ArrayRef),
    )?;
    let (den, _, la, res) =
        run_guarded(&wide_bs, &["s", "ts"], &key_sql, 6 << 20).await?;
    tr.push(format!(
        "key_4mib@6mib => err={} large_allocs={la} post_reserved={res}",
        err_tag(&den)
    ));
    let (rows, m) = run(&wide_bs, &["s", "ts"], &key_sql, 14 << 20, false).await?;
    tr.push(format!("key_4mib@14mib => rows={rows:?} {}", replay_tag(m)));
    for (lbl, arr) in [
        ("null_utf8view_4mib@6mib", null_view_4mib('N')?),
        ("null_utf8_4mib@6mib", null_utf8_4mib('N')?),
    ] {
        let (out, m, la, res) =
            run_guarded(&mk_1row("s", 8, &arr)?, &["s", "ts"], &key_sql, 6 << 20).await?;
        let r = rows_i64(&out?);
        tr.push(format!(
            "{lbl} => rows={r:?} {} large_allocs={la} post_reserved={res}",
            replay_tag(m)
        ));
    }

    // 1,024 flat Utf8View partition keys under 449,000 B pool deny before fill (low live heap)
    // and succeed cleanly under 12 MiB with additional_live_heap <= fill_grant.
    let (wide_keys_bs, wide_key_names) = wide_flat_sv_batches(1024, 8)?;
    let mut wide_sort: Vec<&str> = wide_key_names.iter().map(String::as_str).collect();
    wide_sort.push("ts");
    let wide_key_sql = sql_mr(
        &format!("PARTITION BY {} ", wide_key_names.join(", ")),
        "cnt",
        "COUNT(*) AS cnt",
        "^ A+ C",
        "A AS v = 1, C AS v = 2",
    );
    let (w_den, _, w_peak_deny, _, _, w_denied_req, w_res) =
        run_spied(&wide_keys_bs, &wide_sort, &wide_key_sql, 449_000, 500_000).await?;
    let (w_ok, w_m, w_peak_ok, w_fill_delta, w_grant, _, w_ok_res) =
        run_spied(&wide_keys_bs, &wide_sort, &wide_key_sql, 12 << 20, 500_000).await?;
    let w_rows = rows_i64(&w_ok?);
    assert!(
        w_denied_req >= 500_000 && w_peak_deny + 250_000 < w_peak_ok,
        "1024 flat keys should deny before fill: denied_req={w_denied_req} deny_peak={w_peak_deny} ok_peak={w_peak_ok}"
    );
    assert!(
        w_grant >= 500_000 && w_fill_delta <= w_grant,
        "1024 flat key fill heap delta must stay within fill grant: fill_delta={w_fill_delta} fill_grant={w_grant}"
    );
    tr.push(format!(
        "wide_keys_1024@449k => err={} pre_fill_denied={} post_reserved={w_res}",
        err_tag(&w_den),
        w_denied_req >= 500_000 && w_peak_deny + 250_000 < w_peak_ok
    ));
    tr.push(format!(
        "wide_keys_1024@12mib => rows={w_rows:?} fill_within_grant={} {} post_reserved={w_ok_res}",
        w_fill_delta <= w_grant,
        replay_tag(w_m)
    ));

    // Nested & non-flat partition keys stay gated onto the buffered path with exact parity.
    for (lbl, arr) in non_flat_arrays()? {
        let bs = mk_1row("k", 4, &arr)?;
        let (on, m) = run(&bs, &["k", "ts"], &gated_sql, 0, false).await?;
        let (off, _) = run(&bs, &["k", "ts"], &gated_sql, 0, true).await?;
        let path = if m.0 > 0 { "buffered" } else { "pruned" };
        tr.push(format!(
            "gate/{lbl} => rows={on:?} parity={} path={path}",
            on == off
        ));
    }
    assert_eq!(
        tr.join("\n"),
        "\
small_slice@2mib => rows=[[1, 2048]] replay=0/0 floor=>0 off=ResourcesExhausted
multi_sorted => rows=[[1, 2], [1, 2], [2, 2], [1, 8]] replay=0/0
multi_unsorted => rows=[[1, 2], [1, 2], [2, 2], [1, 8]] replay=0/0
key_4mib@6mib => err=ResourcesExhausted large_allocs=0 post_reserved=0
key_4mib@14mib => rows=[[8]] replay=0/0 floor=>0
null_utf8view_4mib@6mib => rows=[[8]] replay=0/0 floor=>0 large_allocs=0 post_reserved=0
null_utf8_4mib@6mib => rows=[[8]] replay=0/0 floor=>0 large_allocs=0 post_reserved=0
wide_keys_1024@449k => err=ResourcesExhausted pre_fill_denied=true post_reserved=0
wide_keys_1024@12mib => rows=[[8]] fill_within_grant=true replay=0/0 floor=>0 post_reserved=0
gate/List => rows=[[4]] parity=true path=buffered
gate/Struct->Struct->Null => rows=[[4]] parity=true path=buffered"
    );
    Ok(())
}

#[tokio::test]
async fn negative_controls_cached_freeze_and_open_head_zero_replay() -> Result<()> {
    let v0 = |vs: &[i64]| vs.iter().map(|&v| (v, 0)).collect::<Vec<_>>();
    let m_sc = "FIRST(ts) AS f, COUNT(*) AS ca, COUNT(A.*) AS cb";
    let fc = |p, d| sql_mr("", "f, cnt", "FIRST(ts) AS f, COUNT(*) AS cnt", p, d);
    let ov_alt = fc(
        "A B+ C | A | B D",
        "A AS (v%2)=1, B AS ((v/2)%2)=1, C AS ((v/4)%2)=1, D AS ((v/8)%2)=1",
    );
    let cnt_q = |op| {
        sql_mr(
            "",
            "f, ca, cb",
            m_sc,
            "A+ B",
            &format!("A AS v = 1, B AS flag = 1 AND COUNT(A.ts) {op} 2"),
        )
    };
    let mut tr = Vec::new();
    for (lbl, rs, ch, sql) in [
        (
            "count_le_2",
            vec![(1, 0), (1, 0), (1, 0), (2, 1)],
            2,
            cnt_q("<="),
        ),
        (
            "count_ge_2",
            vec![(1, 0), (1, 0), (1, 0), (2, 1)],
            2,
            cnt_q(">="),
        ),
        (
            "nested_rep",
            v0(&[1, 2, 2, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4]),
            3,
            fc(
                "A+ ((B B)+ C)",
                "A AS v=1 OR v=3, B AS v=2 OR v=3, C AS v=4",
            ),
        ),
        ("overlap_alt_1", v0(&[1, 2, 2, 8]), 2, ov_alt.clone()),
        ("overlap_alt_2", v0(&[1, 2, 3, 8]), 2, ov_alt.clone()),
        ("overlap_alt_3", v0(&[1, 3, 2, 8]), 2, ov_alt),
        (
            "bounded_rep",
            v0(&[2, 3, 2, 3, 2, 2, 2, 2, 2, 3, 2, 3, 4]),
            2,
            fc(
                "(BIG_O | (MID_O+ SMALL_O)){2,3} VIP_O",
                "BIG_O AS v=1, MID_O AS v=2, SMALL_O AS v=3, VIP_O AS v=4",
            ),
        ),
    ] {
        let bs = mk3(rs, ch)?;
        let (on, _) = run(&bs, &["ts"], &sql, 0, false).await?;
        let (off, _) = run(&bs, &["ts"], &sql, 0, true).await?;
        tr.push(format!("{lbl} => rows={on:?} parity={}", on == off));
    }

    // Cached physical plan freezes `disable_replay_free_advance` against opposing TaskContext.
    let fbs = mk3((0..256).map(|_| (1, 0)), 16)?;
    let fs = sql_mr(
        "",
        "cnt",
        "COUNT(*) AS cnt",
        "A+ B",
        "A AS v = 1, B AS v = 2",
    );
    for plan_off in [false, true] {
        let plan = ctx_for(plan_off, &fbs, &["ts"], 0)?
            .0
            .sql(&fs)
            .await?
            .create_physical_plan()
            .await?;
        let out = collect(
            plan.clone(),
            ctx_for(!plan_off, &fbs, &["ts"], 0)?.0.task_ctx(),
        )
        .await?;
        let m = metrics(&plan);
        let mode = if m.0 > 0 { "buffered" } else { "pruned" };
        let fl = if m.2 > 0 { ">0" } else { "0" };
        let nr: usize = out.iter().map(RecordBatch::num_rows).sum();
        tr.push(format!(
            "freeze/off={plan_off} => rows={nr} mode={mode} re_prepared={} floor={fl}",
            m.1
        ));
    }

    // Direct open-head controls + short-tail zero-replay matrix.
    let m2 = "MATCH_NUMBER() AS mn, COUNT(*) AS cnt";
    let sql_dj = sql_mr("", "mn, cnt", m2, "A+ B", "A AS v = 1, B AS v = 2");
    let sql_lim = format!("{sql_dj} LIMIT 10");
    let sql_amb = sql_mr("", "mn, cnt", m2, "A+ B", "A AS v >= 1, B AS v = 2");

    let b8 = mk3((0..1024).map(|i| (1 + i64::from((i + 1) % 4 == 0), 0)), 64)?;
    let b7 = mk3(
        (0..4096).map(|i| (1 + i64::from(i < 1000 && (i + 1) % 100 == 0), 0)),
        256,
    )?;
    let amb = mk3(
        (0..1024).map(|i| (if i == 150 || i == 700 { 2 } else { 1 }, 0)),
        64,
    )?;
    let alt = mk3((0..128).map(|i| (1 + (i % 2) as i64, 0)), 1)?;
    for (lbl, bs, sql, cap) in [
        ("in_batch_boundary", &b8, &sql_dj, 256 * 1024),
        ("split_limit_10", &b7, &sql_lim, 256 * 1024),
        ("ambiguous_ab", &amb, &sql_amb, 256 * 1024),
        ("short_tail_128x1", &alt, &sql_dj, 256 * 1024),
    ] {
        let (on, m_on) = run(bs, &["ts"], sql, cap, false).await?;
        let (off, m_off) = run(bs, &["ts"], sql, 0, true).await?;
        let detail = match lbl {
            "in_batch_boundary" => format!(
                "matches={} route={}",
                on.len(),
                if m_on == (0, 0, 0) {
                    "DirectLinear"
                } else {
                    "LaneRunner"
                }
            ),
            "ambiguous_ab" => format!("rows={on:?}"),
            "short_tail_128x1" => {
                format!("matches={} off_re_prepared={}", on.len(), m_off.1)
            }
            _ => format!("matches={}", on.len()),
        };
        tr.push(format!(
            "{lbl} => {detail} parity={} {}",
            on == off,
            replay_tag(m_on)
        ));
    }

    assert_eq!(
        tr.join("\n"),
        "\
count_le_2 => rows=[[1, 3, 2]] parity=true
count_ge_2 => rows=[[0, 4, 3]] parity=true
nested_rep => rows=[[3, 14]] parity=true
overlap_alt_1 => rows=[[0, 1], [2, 2]] parity=true
overlap_alt_2 => rows=[[0, 1], [2, 1]] parity=true
overlap_alt_3 => rows=[[0, 1], [1, 1], [2, 2]] parity=true
bounded_rep => rows=[[2, 11]] parity=true
freeze/off=false => rows=0 mode=pruned re_prepared=0 floor=>0
freeze/off=true => rows=0 mode=buffered re_prepared=2176 floor=0
in_batch_boundary => matches=256 route=DirectLinear parity=true replay=0/0 floor=0
split_limit_10 => matches=10 parity=true replay=0/0 floor=>0
ambiguous_ab => rows=[[1, 701]] parity=true replay=0/0 floor=>0
short_tail_128x1 => matches=64 off_re_prepared=64 parity=true replay=0/0 floor=>0"
    );
    Ok(())
}
