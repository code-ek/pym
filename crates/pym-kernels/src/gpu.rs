//! Small safe helpers over `ffi` (feature `cuda`). The kernels themselves are called through `ffi` by the runtime crate.
use crate::ffi;
use std::ffi::CStr;
use std::os::raw::c_void;

/// CUDA error code returned by the C layer (0 = success).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaError(pub i32);
pub type Result<T> = std::result::Result<T, CudaError>;
pub fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError(rc))
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub sm: i32,
    pub sm_count: i32,
    pub total_mem: usize,
    pub peak_gbps: f64,
}
pub fn device_info(dev: i32) -> Result<DeviceInfo> {
    let mut raw: ffi::PymDeviceInfo = unsafe { std::mem::zeroed() };
    check(unsafe { ffi::pym_device_info(dev, &mut raw) })?;
    let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }.to_string_lossy().into_owned();
    Ok(DeviceInfo { name, sm: raw.sm_major * 10 + raw.sm_minor, sm_count: raw.sm_count, total_mem: raw.total_mem, peak_gbps: raw.peak_gbps })
}

/// Pinned, mapped host memory: the GPU can read it directly (zero copy) through `device_ptr()` and DMA from it at full PCIe speed.
pub struct HostMapped {
    host: *mut c_void,
    dev: *mut c_void,
    pub bytes: usize,
}
unsafe impl Send for HostMapped {}
impl HostMapped {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut h: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::pym_host_alloc_mapped(&mut h, bytes) })?;
        let mut d: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::pym_host_device_ptr(&mut d, h) })?;
        Ok(HostMapped { host: h, dev: d, bytes })
    }
    pub fn host_ptr(&self) -> *mut u8 {
        self.host as *mut u8
    }
    pub fn device_ptr(&self) -> *const u8 {
        self.dev as *const u8
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut u8, self.bytes) }
    }
}
impl Drop for HostMapped {
    fn drop(&mut self) {
        unsafe { ffi::pym_host_free(self.host) };
    }
}
