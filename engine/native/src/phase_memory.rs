//! Resource-bounded host residency and device streaming planner.
//! Sequential phases can reuse budgets; simultaneous phases must be combined
//! by the caller into one aggregate inventory and fixed workspace reservation.
//! Raw tensor bytes are exact; device workspace/driver reserves are caller inputs.
use crate::checkpoint::{Checkpoint, Error};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    pub host_available: u64,
    pub host_reserve: u64,
    pub host_fixed: u64,
    pub host_cache_cap: u64,
    pub device_available: u64,
    pub device_reserve: u64,
    pub device_fixed: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Group {
    pub name: String,
    pub tensors: Vec<String>,
    pub bytes: u64,
    pub largest_tensor: u64,
}
#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub host_budget: u64,
    pub host_resident: u64,
    pub host_groups: usize,
    pub host_largest_tensor: u64,
    pub device_budget: u64,
    pub device_resident: u64,
    pub device_groups: usize,
    pub stream_slots: usize,
    pub stream_slot_bytes: u64,
    pub device_peak: u64,
    pub payload_bytes: u64,
    pub host_uncached: u64,
    pub device_streamed: u64,
}
fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Budget)
}
/// Canonical grouping by layer. Unrecognized tensors are grouped as 'other';
/// numeric blocks sort in forward order rather than lexicographic order.
pub fn inventory(c: &Checkpoint) -> Result<Vec<Group>, Error> {
    let mut groups: BTreeMap<(u8, usize), Group> = BTreeMap::new();
    for (name, t) in c.tensors() {
        let key = if let Some(s) = name.strip_prefix("blocks.") {
            let i = s.split('.').next().and_then(|v| v.parse::<usize>().ok()).ok_or(Error::Invalid("block number"))?;
            if i > 4096 {
                return Err(Error::Budget);
            }
            (1, i)
        } else {
            (0, 0)
        };
        let g = groups.entry(key).or_insert_with(|| Group {
            name: if key.0 == 0 { "other".into() } else { format!("blocks.{}", key.1) },
            tensors: vec![],
            bytes: 0,
            largest_tensor: 0,
        });
        g.bytes = add(g.bytes, t.bytes())?;
        g.largest_tensor = g.largest_tensor.max(t.bytes());
        g.tensors.push(name.clone());
    }
    if groups.is_empty() {
        return Err(Error::Missing);
    }
    Ok(groups.into_values().collect())
}
/// Prefix host cache and prefix device residency. One/two suffix-max streaming
/// slots conservatively reserve full groups. A zero device budget is CPU mode.
/// Device weights are modeled as raw bytes only, not decoded or expanded weights.
pub fn plan(groups: &[Group], r: Resources) -> Result<Plan, Error> {
    if groups.is_empty() || groups.len() > 4098 || groups.iter().any(|g| g.bytes == 0 || g.largest_tensor > g.bytes) {
        return Err(Error::Invalid("phase groups"));
    }
    let hb =
        r.host_available.checked_sub(add(r.host_reserve, r.host_fixed)?).ok_or(Error::Budget)?.min(r.host_cache_cap);
    let db = if r.device_available == 0 {
        if r.device_fixed != 0 || r.device_reserve != 0 {
            return Err(Error::Budget);
        }
        0
    } else {
        r.device_available.checked_sub(add(r.device_reserve, r.device_fixed)?).ok_or(Error::Budget)?
    };
    let mut prefix = vec![0u64; groups.len() + 1];
    let mut suffix = vec![0u64; groups.len() + 1];
    for (i, g) in groups.iter().enumerate() {
        prefix[i + 1] = add(prefix[i], g.bytes)?;
    }
    for i in (0..groups.len()).rev() {
        suffix[i] = suffix[i + 1].max(groups[i].bytes);
    }
    let n = groups.len();
    let total = prefix[n];
    let h = prefix.partition_point(|&v| v <= hb) - 1;
    let mut best = (0usize, 0usize, 0u64);
    if r.device_available != 0 {
        let mut found = false;
        for i in 0..=n {
            let slots = if i == n { 0 } else { (n - i).min(2) };
            let ring = suffix[i].checked_mul(slots as u64).ok_or(Error::Budget)?;
            let peak = add(prefix[i], ring)?;
            if peak <= db {
                best = (i, slots, peak);
                found = true;
            } else if i < n {
                let peak = add(prefix[i], suffix[i])?;
                if peak <= db {
                    best = (i, 1, peak);
                    found = true;
                }
            }
        }
        if !found {
            return Err(Error::Budget);
        }
    }
    let (d, slots, peak) = best;
    Ok(Plan {
        host_budget: hb,
        host_resident: prefix[h],
        host_groups: h,
        host_largest_tensor: groups[..h].iter().map(|g| g.largest_tensor).max().unwrap_or(0),
        device_budget: db,
        device_resident: prefix[d],
        device_groups: d,
        stream_slots: slots,
        stream_slot_bytes: if slots == 0 { 0 } else { suffix[d] },
        device_peak: peak,
        payload_bytes: total,
        host_uncached: total - prefix[h],
        device_streamed: if r.device_available == 0 { 0 } else { total - prefix[d] },
    })
}
/// Install an exact prefix of the inventory in one immutable Checkpoint cache.
/// Cache and all other host reservations share the planner's admitted budget.
pub fn prime(c: &mut Checkpoint, groups: &[Group], p: &Plan) -> Result<(), Error> {
    if p.host_groups > groups.len() || p.host_resident > p.host_budget {
        return Err(Error::Budget);
    }
    let expected = inventory(c)?;
    if expected.len() != groups.len()
        || expected.iter().zip(groups).any(|(a, b)| {
            a.name != b.name || a.tensors != b.tensors || a.bytes != b.bytes || a.largest_tensor != b.largest_tensor
        })
    {
        return Err(Error::Invalid("inventory mismatch"));
    }
    let mut total = 0;
    let mut largest = 0;
    for g in &groups[..p.host_groups] {
        total = add(total, g.bytes)?;
        largest = largest.max(g.largest_tensor);
    }
    if total != p.host_resident || largest != p.host_largest_tensor {
        return Err(Error::Invalid("plan mismatch"));
    }
    c.set_cache_budget(0, 0);
    c.set_cache_budget(
        usize::try_from(total).map_err(|_| Error::Budget)?,
        usize::try_from(largest).map_err(|_| Error::Budget)?,
    );
    for g in &groups[..p.host_groups] {
        for name in &g.tensors {
            if let Err(e) = c.prime_tensor(name) {
                c.set_cache_budget(0, 0);
                return Err(e);
            }
        }
    }
    if c.cache_stats().0 as u64 != total {
        return Err(Error::Invalid("cache accounting"));
    }
    Ok(())
}

/// Live physical headroom is advisory; callers must also coordinate other jobs
/// and enforce any container limits. No extra model allocations are implied.
pub fn available_host_bytes() -> Result<u64, Error> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string("/proc/meminfo")?;
        let line = raw.lines().find_map(|l| l.strip_prefix("MemAvailable:")).ok_or(Error::Missing)?;
        let mut v = line.split_whitespace();
        let kib = v.next().ok_or(Error::Missing)?.parse::<u64>().map_err(|_| Error::Invalid("MemAvailable"))?;
        if v.next() != Some("kB") {
            return Err(Error::Invalid("MemAvailable unit"));
        }
        return kib.checked_mul(1024).ok_or(Error::Budget);
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Status {
            len: u32,
            load: u32,
            total: u64,
            available: u64,
            total_page: u64,
            available_page: u64,
            total_virtual: u64,
            available_virtual: u64,
            extended: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(s: *mut Status) -> i32;
        }
        let mut s = Status {
            len: std::mem::size_of::<Status>() as u32,
            load: 0,
            total: 0,
            available: 0,
            total_page: 0,
            available_page: 0,
            total_virtual: 0,
            available_virtual: 0,
            extended: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut s) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        return Ok(s.available);
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        Err(Error::Unsupported)
    }
}
/// One reusable *checkpoint* cache envelope. Backend cache and scratch
/// are reserved separately. Insufficient headroom means no new cache.
pub fn phase_cache_budget(available: u64, reserve: u64, other_future: u64, cap: u64) -> Result<u64, Error> {
    Ok(available.saturating_sub(add(reserve, other_future)?).min(cap))
}
/// Split concurrent decode cache by exact payload demand, without exceeding
/// either payload or the shared cap. Unused budget is never allocated.
pub fn split_decode_cache(cap: u64, audio: u64, video: u64) -> Result<(u64, u64), Error> {
    let total = add(audio, video)?;
    if total <= cap {
        return Ok((audio, video));
    }
    let a = ((cap as u128 * audio as u128) / total as u128) as u64;
    Ok((a, cap - a))
}
pub fn payload(c: &Checkpoint) -> Result<u64, Error> {
    c.tensors().values().try_fold(0u64, |n, t| add(n, t.bytes()))
}
pub fn configure_lazy(c: &mut Checkpoint, budget: u64) -> Result<u64, Error> {
    let n = budget.min(payload(c)?);
    let n = usize::try_from(n).map_err(|_| Error::Budget)?;
    c.set_cache_budget(n, n);
    Ok(n as u64)
}

// Device phase estimates share the exact fixed arena geometry with the
// OpenCL implementation. Additional staging/fallback bytes are conservative
// reservations, not a prediction of driver/context memory.
pub const MIB: u64 = 1 << 20;
pub const OPENCL_STAGE: u64 = 768 * MIB;
pub const OPENCL_STAGE_SMALL: u64 = 512 * MIB;

/// Staging allowance matching the CUDA rule: 512 MiB for latent sides <= 32
/// (e.g. 512x288, 512x512) and 768 MiB for larger resolutions.
pub const fn opencl_stage_for(lat_h: usize, lat_w: usize) -> u64 {
    if lat_h <= 32 && lat_w <= 32 {
        OPENCL_STAGE_SMALL
    } else {
        OPENCL_STAGE
    }
}
pub const MAX_DIT_TOKENS_CHUNKED: usize = 40_960;
// Match the qualified host defaults even when the native executable is launched directly.
pub const DEFAULT_DIT_DOTS_MIB: usize = 64;
pub const DEFAULT_FFN_CHUNK_TOKENS: usize = 512;
#[derive(Clone, Copy, Debug, Serialize)]
pub struct DevicePhase {
    pub engine_cap: u64,
    pub arena: u64,
    pub workspace_reserve: u64,
    pub cache_cap: u64,
}
pub fn engine_cap(admitted_free: u64, explicit_cap: u64) -> Result<u64, Error> {
    let safety = (admitted_free / 16).clamp(128 * MIB, 512 * MIB);
    let cap = admitted_free.checked_sub(450 * MIB + safety).ok_or(Error::Budget)?.min(explicit_cap);
    if cap == 0 {
        return Err(Error::Budget);
    }
    Ok(cap)
}
/// Reusable row-tiled dot scratch. This does not reduce sequence length or
/// change attention: only transient integer output storage is bounded.
pub fn dit_dot_elems_with_limit(tokens: usize, limit_bytes: usize) -> Result<usize, Error> {
    if tokens == 0 {
        return Err(Error::Budget);
    }
    if limit_bytes == 0 {
        if tokens > 4096 {
            return Err(Error::Budget);
        }
        return tokens.checked_mul(2 * 14336).ok_or(Error::Budget);
    }
    if tokens > MAX_DIT_TOKENS_CHUNKED {
        return Err(Error::Budget);
    }
    let rows = (limit_bytes / 4 / tokens).min(2 * 14336);
    if rows == 0 {
        return Err(Error::Budget);
    }
    // Preserve 16-output-row alignment for Intel DPAS; CUDA uses the same layout.
    let rows = if rows >= 16 { rows / 16 * 16 } else { rows };
    tokens.checked_mul(rows).ok_or(Error::Budget)
}
pub fn dit_dot_elems(tokens: usize) -> Result<usize, Error> {
    let mib = match std::env::var("RUPOKAR_DIT_DOTS_MIB") {
        Ok(v) => v.parse::<usize>().map_err(|_| Error::Invalid("DiT dot scratch MiB"))?,
        Err(std::env::VarError::NotPresent) => DEFAULT_DIT_DOTS_MIB,
        Err(_) => return Err(Error::Invalid("DiT dot scratch MiB")),
    };
    dit_dot_elems_with_limit(tokens, mib.checked_mul(1 << 20).ok_or(Error::Budget)?)
}
pub fn dit_ffn_chunk_tokens_with_limit(tokens: usize, chunk_limit: usize) -> Result<usize, Error> {
    if tokens == 0 {
        return Err(Error::Budget);
    }
    if chunk_limit == 0 {
        if tokens > 4096 {
            return Err(Error::Budget);
        }
        return Ok(tokens);
    }
    if tokens > MAX_DIT_TOKENS_CHUNKED {
        return Err(Error::Budget);
    }
    Ok(tokens.min(chunk_limit))
}
pub fn dit_ffn_chunk_tokens(tokens: usize) -> Result<usize, Error> {
    let lim = match std::env::var("RUPOKAR_FFN_CHUNK_TOKENS") {
        Ok(v) => v.parse::<usize>().map_err(|_| Error::Invalid("DiT FFN chunk tokens"))?,
        Err(std::env::VarError::NotPresent) => DEFAULT_FFN_CHUNK_TOKENS,
        Err(_) => return Err(Error::Invalid("DiT FFN chunk tokens")),
    };
    dit_ffn_chunk_tokens_with_limit(tokens, lim)
}
pub fn dit_arena_bytes_with_limits(
    tokens: usize,
    dot_limit_bytes: usize,
    ffn_chunk_limit: usize,
) -> Result<u64, Error> {
    if tokens == 0 || (tokens > 4096 && (dot_limit_bytes == 0 || ffn_chunk_limit == 0)) {
        return Err(Error::Budget);
    }
    let ffn_tok = dit_ffn_chunk_tokens_with_limit(tokens, ffn_chunk_limit)? as u64;
    let dots = dit_dot_elems_with_limit(tokens, dot_limit_bytes)? as u64;
    let t = tokens as u64;
    let p_elems =
        t.checked_mul(3 * 7168).ok_or(Error::Budget)?.max(ffn_tok.checked_mul(2 * 14336).ok_or(Error::Budget)?);
    let m_elems = t.checked_mul(7168).ok_or(Error::Budget)?.max(ffn_tok.checked_mul(14336).ok_or(Error::Budget)?);
    let per_tok = 2 * 5376 * 4 + 8 + 48 * 2 * 4;
    let tok_bytes = t.checked_mul(per_tok).ok_or(Error::Budget)?;
    let p_bytes = p_elems.checked_mul(4).ok_or(Error::Budget)?;
    let mid_bytes = m_elems.checked_mul(4).ok_or(Error::Budget)?;
    let rot_elems = t.min(ffn_tok).checked_mul(14336).ok_or(Error::Budget)?;
    let rot_bytes = rot_elems.checked_mul(5).ok_or(Error::Budget)?;
    let dots_bytes = dots.checked_mul(4).ok_or(Error::Budget)?;
    let fixed = 4 * 18 * 5376 * 4 + 4 * 16 * 4 + (3 * 5376 + 2 * 128) * 4;
    add(add(add(tok_bytes, p_bytes)?, add(add(mid_bytes, rot_bytes)?, dots_bytes)?)?, fixed)
}
pub fn dit_arena_bytes(tokens: usize) -> Result<u64, Error> {
    let dots_mib = match std::env::var("RUPOKAR_DIT_DOTS_MIB") {
        Ok(v) => v.parse::<usize>().map_err(|_| Error::Invalid("DiT dot scratch MiB"))?,
        Err(std::env::VarError::NotPresent) => DEFAULT_DIT_DOTS_MIB,
        Err(_) => return Err(Error::Invalid("DiT dot scratch MiB")),
    };
    let ffn_chunk = match std::env::var("RUPOKAR_FFN_CHUNK_TOKENS") {
        Ok(v) => v.parse::<usize>().map_err(|_| Error::Invalid("DiT FFN chunk tokens"))?,
        Err(std::env::VarError::NotPresent) => DEFAULT_FFN_CHUNK_TOKENS,
        Err(_) => return Err(Error::Invalid("DiT FFN chunk tokens")),
    };
    dit_arena_bytes_with_limits(tokens, dots_mib.checked_mul(1 << 20).ok_or(Error::Budget)?, ffn_chunk)
}
pub fn vae_arena_bytes(tokens: usize) -> Result<u64, Error> {
    if tokens == 0 || tokens > 5 * 80 * 80 + 5 {
        return Err(Error::Budget);
    }
    let per = 2 * 2048 * 4 + 2 * 8192 * 4 + 3 * 2048 * 4 + 2 * 8192 * 4 + 8192 + 8 + 24 * 2 * 4;
    add((tokens as u64).checked_mul(per).ok_or(Error::Budget)?, 64 * 4)
}
pub const SOL_VAE_CHUNK_ROWS: usize = 1024;
/// Exact GPU arena bytes for token-chunked overlap-free Sol-H3-VAE at latent spatial size `[h, w]`.
pub fn sol_vae_arena_bytes(h: usize, w: usize) -> Result<u64, Error> {
    if h == 0 || w == 0 || h > 90 || w > 120 {
        return Err(Error::Budget);
    }
    let slot_rows = (5u64).checked_mul(h as u64).and_then(|v| v.checked_mul(w as u64)).and_then(|v| v.checked_add(5)).ok_or(Error::Budget)?;
    let chunk_rows = slot_rows.min(SOL_VAE_CHUNK_ROWS as u64);
    let slot_bytes = slot_rows.checked_mul(73_920).ok_or(Error::Budget)?;
    let chunk_bytes = chunk_rows.checked_mul(180_424).ok_or(Error::Budget)?;
    add(add(slot_bytes, chunk_bytes)?, 256 + 4 * MIB)
}
pub fn sol_vae_phase(
    cap: u64,
    requested_cache: u64,
    stage: u64,
    lat: [usize; 3],
) -> Result<(usize, DevicePhase), Error> {
    if lat.contains(&0) {
        return Err(Error::Invalid("latent shape"));
    }
    let arena = sol_vae_arena_bytes(lat[1], lat[2])?;
    let p = device_phase(cap, arena, stage, requested_cache)?;
    let tile = lat[1].max(lat[2]).saturating_mul(16).max(256);
    Ok((tile, p))
}
pub fn device_phase(cap: u64, arena: u64, stage: u64, requested_cache: u64) -> Result<DevicePhase, Error> {
    // One backend staging allowance, one independent raw-weight fallback,
    // plus bias/LUT/norm/small temporary margin. The hard allocator still
    // enforces the actual cap on every buffer.
    let workspace = add(stage.checked_mul(2).ok_or(Error::Budget)?, 64 * MIB)?;
    let remaining = cap.checked_sub(add(arena, workspace)?).ok_or(Error::Budget)?;
    Ok(DevicePhase { engine_cap: cap, arena, workspace_reserve: workspace, cache_cap: remaining.min(requested_cache) })
}
/// Choose largest legal spatial tile which admits exact arena and staging.
pub fn video_phase(
    cap: u64,
    requested_cache: u64,
    stage: u64,
    lat: [usize; 3],
    forced: Option<usize>,
) -> Result<(usize, DevicePhase), Error> {
    if lat.contains(&0) {
        return Err(Error::Invalid("latent shape"));
    }
    let temporal = crate::vae_plan::Temporal::new(lat[0])?;
    let window = temporal.chunk(0).ok_or(Error::Budget)?.len();
    let max_side = lat[1].max(lat[2]).clamp(16, 32) * 16;
    if let Some(t) = forced {
        if !(256..=512).contains(&t) || t % 16 != 0 {
            return Err(Error::Invalid("VAE tile"));
        }
    }
    let candidates: Vec<_> =
        if let Some(t) = forced { vec![t] } else { (16..(max_side / 16 + 1)).rev().map(|v| v * 16).collect() };
    for tile in candidates {
        let tokens = window
            .checked_mul(lat[1].min(tile / 16))
            .and_then(|x| x.checked_mul(lat[2].min(tile / 16)))
            .and_then(|x| x.checked_add(5))
            .ok_or(Error::Budget)?;
        if let Ok(p) = device_phase(cap, vae_arena_bytes(tokens)?, stage, requested_cache) {
            return Ok((tile, p));
        }
    }
    Err(Error::Budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn group(bytes: u64) -> Group {
        Group { name: "test".into(), tensors: vec![], bytes, largest_tensor: bytes }
    }
    fn resources(h: u64, d: u64) -> Resources {
        Resources {
            host_available: h,
            host_reserve: 0,
            host_fixed: 0,
            host_cache_cap: u64::MAX,
            device_available: d,
            device_reserve: 0,
            device_fixed: 0,
        }
    }
    #[test]
    fn exact_prefix_and_reserves() {
        let g = [group(10), group(20), group(30)];
        let mut r = resources(45, 0);
        r.host_reserve = 5;
        r.host_fixed = 10;
        let p = plan(&g, r).unwrap();
        assert_eq!((p.host_groups, p.host_resident, p.host_uncached), (2, 30, 30));
        r.host_fixed = 41;
        assert!(plan(&g, r).is_err());
        assert!(plan(&[group(u64::MAX), group(1)], resources(u64::MAX, 0)).is_err());
    }
    #[test]
    fn shared_phase_budget_and_decode_split() {
        assert_eq!(phase_cache_budget(100, 20, 30, 80).unwrap(), 50);
        assert_eq!(phase_cache_budget(20, 20, 30, 80).unwrap(), 0);
        assert!(phase_cache_budget(100, u64::MAX, 1, 80).is_err());
        for cap in 0..30 {
            for a in 0..20 {
                for v in 0..20 {
                    let (x, y) = split_decode_cache(cap, a, v).unwrap();
                    assert!(x <= a && y <= v);
                    assert_eq!(x + y, cap.min(a + v));
                }
            }
        }
        assert!(split_decode_cache(1, u64::MAX, 1).is_err());
    }
    #[test]
    fn dit_dot_tile_budget() {
        for tokens in 1..=4096 {
            let full = dit_dot_elems_with_limit(tokens, 0).unwrap();
            let capped = dit_dot_elems_with_limit(tokens, 128 << 20).unwrap();
            assert_eq!(full, tokens * 28672);
            assert!(capped <= full && capped * 4 <= 128 << 20);
            assert_eq!((capped / tokens) % 16, 0);
            let rows = capped / tokens;
            for n in [5376, 16128, 28672] {
                assert!(rows.min(n) * tokens <= capped);
                assert_eq!((0..n).step_by(rows).map(|base| (n - base).min(rows)).sum::<usize>(), n);
            }
        }
        assert!(dit_dot_elems_with_limit(4096, 1).is_err());
        assert!(dit_dot_elems_with_limit(4097, 0).is_err());
    }
    #[test]
    fn device_geometry_and_cap() {
        assert_eq!(dit_arena_bytes_with_limits(1, 0, 0).unwrap(), 2015880);
        assert_eq!(vae_arena_bytes(1).unwrap(), 180680);
        assert!(dit_arena_bytes_with_limits(4097, 0, 0).is_err());
        // 124 frames at 512x288 plus 172 context and 414 audio tokens.
        let tokens = 37 * 9 * 16 + 172 + 414;
        let arena = dit_arena_bytes_with_limits(tokens, DEFAULT_DIT_DOTS_MIB * (1 << 20), DEFAULT_FFN_CHUNK_TOKENS).unwrap();
        let cap = engine_cap(4096 * MIB, u64::MAX).unwrap();
        assert!(device_phase(cap, arena, OPENCL_STAGE, 2048 * MIB).is_ok());
        assert_eq!(opencl_stage_for(18, 32), OPENCL_STAGE_SMALL);
        assert_eq!(opencl_stage_for(36, 64), OPENCL_STAGE);
        // 4 GB laptop envelope (3187.5 MiB engine cap, 971.8 MiB DiT arena):
        // 512 MiB staging frees 512 MiB for resident DiT weights while staying <= cap.
        let laptop_cap = 3_342_336_000u64;
        let laptop_arena = 1_019_018_400u64;
        let p_old = device_phase(laptop_cap, laptop_arena, OPENCL_STAGE, laptop_cap).unwrap();
        let p_new = device_phase(laptop_cap, laptop_arena, opencl_stage_for(18, 32), laptop_cap).unwrap();
        assert_eq!(p_new.cache_cap - p_old.cache_cap, 512 * MIB);
        assert!(p_new.arena + p_new.workspace_reserve + p_new.cache_cap <= laptop_cap);
        let full_hd = dit_arena_bytes_with_limits(1831, 0, 0).unwrap();
        let chunked_hd = dit_arena_bytes_with_limits(1831, 64 * (1 << 20), 512).unwrap();
        assert!(
            chunked_hd < full_hd,
            "chunked FFN + bounded dots must reduce HD arena bytes: {chunked_hd} < {full_hd}"
        );
        assert!(dit_arena_bytes_with_limits(5584, 0, 512).is_err());
        assert!(dit_arena_bytes_with_limits(5584, 64 * (1 << 20), 0).is_err());
        assert!(vae_arena_bytes(usize::MAX).is_err());
        let cap = engine_cap(4096 * MIB, u64::MAX).unwrap();
        assert_eq!(cap, 3390 * MIB);
        let long_arena = dit_arena_bytes_with_limits(5584, 64 * (1 << 20), 512).unwrap();
        let long_phase = device_phase(cap, long_arena, OPENCL_STAGE, 2048 * MIB).unwrap();
        assert!(long_phase.arena + long_phase.workspace_reserve + long_phase.cache_cap <= cap);
        assert!(engine_cap(128 * MIB, u64::MAX).is_err());
        for mib in 2048..=4096 {
            if let Ok((tile, p)) = video_phase(mib * MIB, 2048 * MIB, OPENCL_STAGE, [12, 32, 32], None) {
                assert!(p.arena + p.workspace_reserve + p.cache_cap <= mib * MIB);
                assert!((256..=512).contains(&tile));
                if tile < 512 {
                    assert!(video_phase(mib * MIB, 2048 * MIB, OPENCL_STAGE, [12, 32, 32], Some(tile + 16)).is_err());
                }
            }
        }
        assert!(video_phase(128 * MIB, 0, OPENCL_STAGE, [7, 32, 32], None).is_err());
        let (_tile_576, sol_576) = sol_vae_phase(cap, 2048 * MIB, OPENCL_STAGE, [37, 36, 64]).unwrap();
        assert!(sol_576.arena + sol_576.workspace_reserve + sol_576.cache_cap <= cap);
        let (_tile_720, sol_720) = sol_vae_phase(cap, 2048 * MIB, OPENCL_STAGE, [37, 45, 80]).unwrap();
        assert!(sol_720.arena + sol_720.workspace_reserve + sol_720.cache_cap <= cap);
    }
    #[test]
    fn ring_matches_oracle() {
        for a in 1..8 {
            for b in 1..8 {
                for c in 1..8 {
                    for cap in 1..24 {
                        let g = [group(a), group(b), group(c)];
                        let sizes = [a, b, c];
                        let mut expected = None;
                        for i in 0..=3 {
                            let pre: u64 = sizes[..i].iter().sum();
                            let max = sizes[i..].iter().copied().max().unwrap_or(0);
                            for slots in 1..=2 {
                                let s = slots.min(3 - i);
                                let peak = pre + s as u64 * max;
                                if peak <= cap {
                                    expected = Some((i, s, peak));
                                }
                            }
                        }
                        match (expected, plan(&g, resources(100, cap))) {
                            (Some(e), Ok(p)) => assert_eq!((p.device_groups, p.stream_slots, p.device_peak), e),
                            (None, Err(_)) => {}
                            _ => panic!("planner mismatch"),
                        }
                    }
                }
            }
        }
    }
}
