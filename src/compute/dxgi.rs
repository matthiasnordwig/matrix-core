//! The graphics adapters DirectML can run on (Windows), numbered as DirectML numbers them: the
//! DXGI adapter index (`IDXGIFactory1::EnumAdapters1`), which `onnx_ep::session_on_adapter` passes
//! as the device id. A laptop with Intel and NVIDIA graphics lists both; the image encoder and the
//! search model's passages measure each ([`candidates`], `embedding/vision_way.rs`,
//! `embedding/passage_way.rs`) instead of guessing from the kind of device.
//!
//! [`adapters`] reads them (Windows with `onnx`; empty elsewhere: no DirectML there). The driver version
//! (`CheckInterfaceSupport`, the user-mode driver's version) is part of the key under which a
//! measured choice is kept, so a new driver measures again.

use super::Gpu;

/// One DXGI adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxgiAdapter {
    /// DXGI index = DirectML's device id.
    pub index: u32,
    pub name: String,
    pub vendor_id: u16,
    /// The maker's device and subsystem ids (`DeviceId`, `SubSysId`): with vendor, memory and
    /// driver the identity of the hardware ([`candidates`]).
    pub device_id: u32,
    pub subsys_id: u32,
    /// Microsoft's software renderer (WARP).
    pub software: bool,
    /// Dedicated video memory in bytes.
    pub memory: u64,
    /// The adapter's LUID (high part << 32 | low part): names it in the system's graphics memory
    /// counters (`device_memory::adapter_use`).
    pub luid: u64,
    pub driver: String,
}

impl DxgiAdapter {
    /// As a [`Gpu`] for `probe_key`.
    pub fn as_gpu(&self) -> Gpu {
        Gpu { name: self.name.clone(), integrated: false, memory_total: self.memory, driver: self.driver.clone() }
    }
}

/// The adapters a measured ONNX way tries on DirectML: none without DirectML (`directml`: a Windows
/// build) or without a model file prepared for it (`prepared`; the search model needs none); else every adapter of a real
/// maker with its driver — no software renderer, no virtual or server display chip
/// (`driver::vendor`; without its driver a card shows as Microsoft's) — each piece of hardware once.
pub fn candidates(directml: bool, prepared: bool, adapters: &[DxgiAdapter]) -> Vec<DxgiAdapter> {
    if !directml || !prepared {
        return Vec::new();
    }
    let mut out: Vec<DxgiAdapter> = Vec::new();
    for a in adapters.iter().filter(|a| !a.software && super::driver::vendor(a.vendor_id).is_some()) {
        if !out.iter().any(|o| same_hardware(o, a)) {
            out.push(a.clone());
        }
    }
    out
}

/// Whether two adapters are the same hardware with the same driver: DXGI may list one card several
/// times (a VM with several virtual displays), and each extra session on it takes graphics memory
/// while measuring. Ids, memory and driver, not the name (a maker's string) nor the LUID (one per
/// listed adapter); identical cards that are really several measure the same, so one measurement
/// serves them all (only the lowest index is tried).
fn same_hardware(a: &DxgiAdapter, b: &DxgiAdapter) -> bool {
    (a.vendor_id, a.device_id, a.subsys_id, a.memory, &a.driver) == (b.vendor_id, b.device_id, b.subsys_id, b.memory, &b.driver)
}

/// The DXGI adapters present now (Windows); empty elsewhere or when DXGI cannot be asked.
pub fn adapters() -> Vec<DxgiAdapter> {
    #[cfg(all(windows, feature = "onnx"))]
    {
        windows_dxgi::list()
    }
    #[cfg(not(all(windows, feature = "onnx")))]
    {
        Vec::new()
    }
}

/// DXGI's view of adapter `luid`'s own memory for this process (Windows; elsewhere `None`): the
/// budget the system gives it there (what other programs use already taken off) and its use.
pub fn video_memory(luid: u64) -> Option<(u64, u64)> {
    #[cfg(all(windows, feature = "onnx"))]
    {
        windows_dxgi::video_memory(luid)
    }
    #[cfg(not(all(windows, feature = "onnx")))]
    {
        let _ = luid;
        None
    }
}

#[cfg(all(windows, feature = "onnx"))]
mod windows_dxgi {
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIDevice, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE};

    use super::DxgiAdapter;

    pub fn list() -> Vec<DxgiAdapter> {
        // SAFETY: plain COM factory creation; the interfaces are released when dropped.
        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else { return Vec::new() };
        let mut out = Vec::new();
        for index in 0..16u32 {
            // SAFETY: EnumAdapters1 fails (DXGI_ERROR_NOT_FOUND) past the last adapter.
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else { break };
            // SAFETY: `adapter` is a live IDXGIAdapter1.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else { continue };
            let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
            // SAFETY: as above; the call only reports the user-mode driver's version.
            let driver = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
                .map(|v| {
                    let v = v as u64;
                    format!("{}.{}.{}.{}", v >> 48, (v >> 32) & 0xffff, (v >> 16) & 0xffff, v & 0xffff)
                })
                .unwrap_or_default();
            out.push(DxgiAdapter {
                index,
                name: String::from_utf16_lossy(&desc.Description[..len]),
                vendor_id: desc.VendorId as u16,
                device_id: desc.DeviceId,
                subsys_id: desc.SubSysId,
                software: desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0,
                memory: desc.DedicatedVideoMemory as u64,
                luid: ((desc.AdapterLuid.HighPart as u32 as u64) << 32) | desc.AdapterLuid.LowPart as u64,
                driver,
            });
        }
        out
    }

    pub fn video_memory(luid: u64) -> Option<(u64, u64)> {
        use windows::Win32::Foundation::LUID;
        use windows::Win32::Graphics::Dxgi::{IDXGIAdapter3, IDXGIFactory4, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO};
        // SAFETY: plain COM factory creation; the interfaces are released when dropped.
        let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory4>() }.ok()?;
        let id = LUID { LowPart: (luid & 0xffff_ffff) as u32, HighPart: (luid >> 32) as i32 };
        // SAFETY: fails for a LUID no adapter has.
        let adapter: IDXGIAdapter3 = unsafe { factory.EnumAdapterByLuid(id) }.ok()?;
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: `info` is a valid out-pointer for the call.
        unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.ok()?;
        Some((info.Budget, info.CurrentUsage))
    }
}
