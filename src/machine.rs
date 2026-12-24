//! What this machine has free right now.
//!
//! On Windows the cards come from DXGI and their usage from the system-wide
//! `GPU Adapter Memory \ Dedicated Usage` counter, which is right when another
//! process holds the card. The CUDA runtime and the Vulkan backend both report
//! more free memory than there is. Elsewhere the reading is nvidia-smi's, and a
//! card it does not cover is listed with its free memory unknown.

use std::process::Command;

#[derive(Clone)]
pub struct Gpu {
    pub name: String,
    /// Dedicated memory in MiB, 0 when unknown.
    pub total_mb: u64,
    /// Dedicated memory in use by every process, when it can be read.
    pub used_mb: Option<u64>,
    pub integrated: bool,
    /// Whether a monitor is attached to this card, when known. A laptop's NVIDIA card
    /// usually has none: the integrated GPU drives the screen.
    pub display: Option<bool>,
    /// Free memory by nvidia-smi for the same card, as a cross-check of `used_mb`.
    pub smi_free_mb: Option<u64>,
    id: GpuId,
}

#[derive(Clone, Copy)]
enum GpuId {
    /// A Windows adapter, by locally unique id (high, low).
    #[cfg_attr(not(windows), allow(dead_code))]
    Luid(u32, u32),
    NvidiaIndex(u32),
    #[cfg_attr(windows, allow(dead_code))]
    Unknown,
}

const MB_PER_GB: f64 = 1024.0;

impl Gpu {
    /// A card for tests: name, total and used memory in MiB.
    #[cfg(test)]
    pub fn fake(name: &str, total_mb: u64, used_mb: u64) -> Gpu {
        Gpu {
            name: name.into(),
            total_mb,
            used_mb: Some(used_mb),
            integrated: false,
            display: None,
            smi_free_mb: None,
            id: GpuId::Unknown,
        }
    }

    pub fn total_gb(&self) -> f64 {
        self.total_mb as f64 / MB_PER_GB
    }

    pub fn free_gb(&self) -> Option<f64> {
        self.used_mb.map(|used| self.total_mb.saturating_sub(used) as f64 / MB_PER_GB)
    }

    /// VRAM to keep free on this card on top of a job: see [`crate::choose::vram_margin_gb`].
    pub fn margin_gb(&self) -> f64 {
        crate::choose::vram_margin_gb(self.display)
    }

    /// Read the card's usage again, for sampling during a run.
    pub fn used_now_mb(&self) -> Option<u64> {
        match self.id {
            #[cfg(windows)]
            GpuId::Luid(high, low) => windows_gpu::dedicated_usage_mb().get(&(high, low)).copied(),
            #[cfg(not(windows))]
            GpuId::Luid(..) => None,
            GpuId::NvidiaIndex(index) => nvidia_smi().into_iter().find(|g| g.index == index).map(|g| g.used_mb),
            GpuId::Unknown => None,
        }
    }
}

pub struct Machine {
    pub ram_total_gb: f64,
    pub ram_free_gb: f64,
    pub gpus: Vec<Gpu>,
}

/// Read RAM and every real card. Integrated GPUs are left out unless asked for;
/// software adapters always are.
pub fn probe(all_cards: bool) -> Machine {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let mut gpus = gpus();
    gpus.retain(|gpu| all_cards || !gpu.integrated);
    Machine {
        ram_total_gb: system.total_memory() as f64 / GB,
        ram_free_gb: system.available_memory() as f64 / GB,
        gpus,
    }
}

/// Reads one process's resident memory, for the bench sampler.
pub struct ProcessMemory {
    system: sysinfo::System,
    pid: sysinfo::Pid,
}

impl ProcessMemory {
    pub fn new(pid: u32) -> Self {
        ProcessMemory { system: sysinfo::System::new(), pid: sysinfo::Pid::from_u32(pid) }
    }

    /// Resident memory (working set) in MiB, pages mapped from model files included; `None` once the process is gone.
    pub fn resident_mb(&mut self) -> Option<u64> {
        use sysinfo::{ProcessRefreshKind, ProcessesToUpdate};
        self.system.refresh_processes_specifics(
            ProcessesToUpdate::Some(&[self.pid]),
            true,
            ProcessRefreshKind::nothing().with_memory(),
        );
        Some(self.system.process(self.pid)?.memory() / (1024 * 1024))
    }
}

/// The operating system's own peaks for a finished child, in MiB: (working set, private bytes).
/// Private bytes cannot be dropped back to a file, so they are what the job really costs in RAM.
#[cfg(windows)]
pub fn process_peaks_mb(child: &std::process::Child) -> Option<(u64, u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    let mut counters = PROCESS_MEMORY_COUNTERS_EX {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        ..Default::default()
    };
    let handle = HANDLE(child.as_raw_handle() as isize);
    let ok = unsafe {
        K32GetProcessMemoryInfo(handle, &mut counters as *mut _ as *mut PROCESS_MEMORY_COUNTERS, counters.cb)
    };
    const MB: usize = 1024 * 1024;
    ok.as_bool().then_some(((counters.PeakWorkingSetSize / MB) as u64, (counters.PeakPagefileUsage / MB) as u64))
}

#[cfg(not(windows))]
pub fn process_peaks_mb(_child: &std::process::Child) -> Option<(u64, u64)> {
    None
}

pub fn ram_free_mb() -> u64 {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    system.available_memory() / (1024 * 1024)
}

struct SmiGpu {
    index: u32,
    name: String,
    total_mb: u64,
    used_mb: u64,
}

fn parse_nvidia_smi(text: &str) -> Vec<SmiGpu> {
    text.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if parts.len() != 4 {
                return None;
            }
            Some(SmiGpu {
                index: parts[0].parse().ok()?,
                name: parts[1].to_string(),
                total_mb: parts[2].parse().ok()?,
                used_mb: parts[3].parse().ok()?,
            })
        })
        .collect()
}

fn nvidia_smi() -> Vec<SmiGpu> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"])
        .output();
    match output {
        Ok(output) if output.status.success() => parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout)),
        _ => Vec::new(),
    }
}

fn smi_gpu(gpu: SmiGpu) -> Gpu {
    Gpu {
        name: gpu.name,
        total_mb: gpu.total_mb,
        used_mb: Some(gpu.used_mb),
        integrated: false,
        display: None,
        smi_free_mb: None,
        id: GpuId::NvidiaIndex(gpu.index),
    }
}

/// `luid_0x00000000_0x0001609b_phys_0` -> (0, 0x1609b).
#[cfg_attr(not(windows), allow(dead_code))]
fn parse_luid(instance: &str) -> Option<(u32, u32)> {
    let mut parts = instance.strip_prefix("luid_")?.split('_');
    let mut hex = || u32::from_str_radix(parts.next()?.strip_prefix("0x")?, 16).ok();
    Some((hex()?, hex()?))
}

#[cfg(windows)]
fn gpus() -> Vec<Gpu> {
    let adapters = windows_gpu::adapters();
    let mut smi = nvidia_smi();
    if adapters.is_empty() {
        return smi.into_iter().map(smi_gpu).collect();
    }
    let usage = windows_gpu::dedicated_usage_mb();
    adapters
        .into_iter()
        .map(|adapter| {
            // The same card by nvidia-smi: the first one left with this name.
            let twin = smi.iter().position(|g| g.name == adapter.name).map(|i| smi.remove(i));
            Gpu {
                name: adapter.name,
                total_mb: adapter.dedicated_mb,
                used_mb: usage.get(&adapter.luid).copied(),
                integrated: adapter.integrated,
                display: Some(adapter.display),
                smi_free_mb: twin.map(|g| g.total_mb.saturating_sub(g.used_mb)),
                id: GpuId::Luid(adapter.luid.0, adapter.luid.1),
            }
        })
        .collect()
}

#[cfg(not(windows))]
fn gpus() -> Vec<Gpu> {
    let smi = nvidia_smi();
    let covered = !smi.is_empty();
    let mut gpus: Vec<Gpu> = smi.into_iter().map(smi_gpu).collect();
    gpus.extend(sysfs_cards(covered));
    gpus
}

/// Cards the kernel knows that nvidia-smi does not cover. Their memory is not read: unknown, not guessed.
#[cfg(not(windows))]
fn sysfs_cards(nvidia_covered: bool) -> Vec<Gpu> {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else { return Vec::new() };
    let mut names: Vec<String> = entries.flatten().filter_map(|e| e.file_name().into_string().ok()).collect();
    names.sort();
    let mut cards = Vec::new();
    for name in names {
        let is_card = name.strip_prefix("card").is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()));
        if !is_card {
            continue;
        }
        let vendor = std::fs::read_to_string(format!("/sys/class/drm/{name}/device/vendor")).unwrap_or_default();
        let maker = match vendor.trim() {
            "0x10de" if nvidia_covered => continue,
            "0x10de" => "NVIDIA",
            "0x8086" => "Intel",
            "0x1002" => "AMD",
            _ => continue,
        };
        cards.push(Gpu {
            name: format!("{maker} GPU ({name})"),
            total_mb: 0,
            used_mb: None,
            integrated: false,
            display: None,
            smi_free_mb: None,
            id: GpuId::Unknown,
        });
    }
    cards
}

#[cfg(windows)]
mod windows_gpu {
    use super::parse_luid;
    use std::collections::HashMap;
    use windows::core::w;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12CreateDevice, ID3D12Device, D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_DATA_ARCHITECTURE,
    };
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE,
    };
    use windows::Win32::System::Performance::{
        PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW, PdhOpenQueryW,
        PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE,
    };

    pub struct Adapter {
        pub name: String,
        pub dedicated_mb: u64,
        pub luid: (u32, u32),
        pub integrated: bool,
        /// A monitor is attached (DXGI lists an output).
        pub display: bool,
    }

    const MIB: u64 = 1024 * 1024;

    /// Every hardware adapter DXGI lists. Software adapters are dropped here.
    pub fn adapters() -> Vec<Adapter> {
        let mut found = Vec::new();
        // SAFETY: plain COM calls; every out value is checked before use.
        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else { return found };
        for index in 0.. {
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else { break };
            let mut desc = DXGI_ADAPTER_DESC1::default();
            if unsafe { adapter.GetDesc1(&mut desc) }.is_err() {
                continue;
            }
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let length = desc.Description.iter().position(|c| *c == 0).unwrap_or(desc.Description.len());
            found.push(Adapter {
                name: String::from_utf16_lossy(&desc.Description[..length]).trim().to_string(),
                dedicated_mb: desc.DedicatedVideoMemory as u64 / MIB,
                luid: (desc.AdapterLuid.HighPart as u32, desc.AdapterLuid.LowPart),
                integrated: shares_system_memory(&adapter),
                // SAFETY: plain COM call; only success is looked at.
                display: unsafe { adapter.EnumOutputs(0) }.is_ok(),
            });
        }
        found
    }

    /// True for an adapter whose "video memory" is system RAM (an integrated GPU).
    fn shares_system_memory(adapter: &IDXGIAdapter1) -> bool {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: the device is only used after creation succeeded, and the
        // feature struct is the one D3D12_FEATURE_ARCHITECTURE expects.
        unsafe {
            if D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                return false;
            }
            let Some(device) = device else { return false };
            let mut data = D3D12_FEATURE_DATA_ARCHITECTURE::default();
            let size = std::mem::size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() as u32;
            let pointer = &mut data as *mut D3D12_FEATURE_DATA_ARCHITECTURE as *mut core::ffi::c_void;
            device.CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, pointer, size).is_ok() && data.UMA.as_bool()
        }
    }

    /// Dedicated memory in use on each adapter, by LUID, summed over all processes.
    pub fn dedicated_usage_mb() -> HashMap<(u32, u32), u64> {
        let mut usage = HashMap::new();
        // SAFETY: the query handle is closed on every path; the item buffer is
        // aligned for the item type and as large as PDH asked for.
        unsafe {
            let mut query = 0isize;
            if PdhOpenQueryW(None, 0, &mut query) != 0 {
                return usage;
            }
            let mut counter = 0isize;
            let path = w!("\\GPU Adapter Memory(*)\\Dedicated Usage");
            if PdhAddEnglishCounterW(query, path, 0, &mut counter) == 0 && PdhCollectQueryData(query) == 0 {
                let (mut bytes, mut count) = (0u32, 0u32);
                // The first call reports the size needed.
                let _ = PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut bytes, &mut count, None);
                let mut buffer = vec![0u64; (bytes as usize).div_ceil(8) + 1];
                let items = buffer.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W;
                if PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut bytes, &mut count, Some(items)) == 0 {
                    for item in std::slice::from_raw_parts(items, count as usize) {
                        let Ok(name) = item.szName.to_string() else { continue };
                        let value = item.FmtValue.Anonymous.largeValue.max(0) as u64;
                        if let Some(luid) = parse_luid(&name) {
                            *usage.entry(luid).or_insert(0) += value / MIB;
                        }
                    }
                }
            }
            PdhCloseQuery(query);
        }
        usage
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_instance_names_give_the_luid() {
        assert_eq!(parse_luid("luid_0x00000000_0x0001609b_phys_0"), Some((0, 0x1609b)));
        assert_eq!(parse_luid("luid_0x00000001_0x0001969D_phys_1"), Some((1, 0x1969d)));
        assert_eq!(parse_luid("_Total"), None);
        assert_eq!(parse_luid("luid_0x0000_phys_0"), None);
    }

    #[test]
    fn nvidia_smi_lines_parse() {
        let gpus = parse_nvidia_smi("0, NVIDIA GeForce RTX 4060 Ti, 16380, 1416\nnot a gpu line\n");
        assert_eq!(gpus.len(), 1);
        let gpu = smi_gpu(gpus.into_iter().next().unwrap());
        assert_eq!((gpu.name.as_str(), gpu.total_mb, gpu.used_mb), ("NVIDIA GeForce RTX 4060 Ti", 16380, Some(1416)));
        assert!((gpu.free_gb().unwrap() - 14.61).abs() < 0.01);
    }

    #[test]
    fn a_card_that_cannot_be_read_has_unknown_free_memory() {
        let gpu = Gpu {
            name: "x".into(),
            total_mb: 0,
            used_mb: None,
            integrated: false,
            display: None,
            smi_free_mb: None,
            id: GpuId::Unknown,
        };
        assert_eq!(gpu.free_gb(), None);
        assert_eq!(gpu.used_now_mb(), None);
    }
}
