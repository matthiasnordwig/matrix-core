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
    /// Microsoft's software renderer (WARP).
    pub software: bool,
    /// Dedicated video memory in bytes.
    pub memory: u64,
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
/// (`driver::vendor`; without its driver a card shows as Microsoft's).
pub fn candidates(directml: bool, prepared: bool, adapters: &[DxgiAdapter]) -> Vec<DxgiAdapter> {
    if !directml || !prepared {
        return Vec::new();
    }
    adapters.iter().filter(|a| !a.software && super::driver::vendor(a.vendor_id).is_some()).cloned().collect()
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
                software: desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0,
                memory: desc.DedicatedVideoMemory as u64,
                driver,
            });
        }
        out
    }
}
