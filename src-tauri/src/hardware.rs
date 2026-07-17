use std::process::Command;

use serde_json::Value;
use sysinfo::System;

use crate::domain::{
    BackendCapability, CapabilityMatrix, GpuProfile, HardwareProfile, NpuProfile, SpeechBackend,
    TranslationBackend,
};

pub fn detect_hardware() -> HardwareProfile {
    let mut system = System::new_all();
    system.refresh_all();

    let mut profile = HardwareProfile {
        os: std::env::consts::OS.into(),
        architecture: std::env::consts::ARCH.into(),
        cpu_name: system
            .cpus()
            .first()
            .map(|cpu| cpu.brand().trim().to_owned())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| "Unknown CPU".into()),
        logical_cores: std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or_else(|_| system.cpus().len().max(1)),
        total_memory_mb: system.total_memory() / 1_048_576,
        available_memory_mb: system.available_memory() / 1_048_576,
        is_on_battery: detect_power_state(),
        gpus: Vec::new(),
        npus: Vec::new(),
        detection_warnings: Vec::new(),
    };

    detect_platform_accelerators(&mut profile);
    profile
}

#[cfg(windows)]
fn detect_power_state() -> Option<bool> {
    let value = run_powershell_json(
        "Get-CimInstance Win32_Battery | Select-Object BatteryStatus | ConvertTo-Json -Compress",
    )
    .ok()?;
    let item = json_items(&value).into_iter().next()?;
    let status = json_u64(item, "BatteryStatus")?;
    Some(matches!(status, 1 | 4 | 5 | 11))
}

#[cfg(target_os = "macos")]
fn detect_power_state() -> Option<bool> {
    let output = Command::new("pmset").args(["-g", "batt"]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).to_ascii_lowercase();
    if text.contains("battery power") {
        Some(true)
    } else if text.contains("ac power") {
        Some(false)
    } else {
        None
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
fn detect_power_state() -> Option<bool> {
    None
}

pub fn build_capabilities(profile: &HardwareProfile) -> CapabilityMatrix {
    let has_metal = profile.gpus.iter().any(|gpu| gpu.supports_metal);
    let has_cuda = profile.gpus.iter().any(|gpu| gpu.supports_cuda);
    let has_openvino_gpu = profile.gpus.iter().any(|gpu| gpu.supports_openvino);
    let has_openvino_npu = profile.npus.iter().any(|npu| npu.supports_openvino);

    CapabilityMatrix {
        speech_backends: vec![
            capability(SpeechBackend::Mock, true, true, None),
            capability(
                SpeechBackend::WhisperCppCpu,
                true,
                cfg!(feature = "whisper-cpu"),
                (!cfg!(feature = "whisper-cpu"))
                    .then_some("whisper-cpu featureなしでビルドされています"),
            ),
            capability(
                SpeechBackend::WhisperCppMetal,
                has_metal,
                cfg!(feature = "whisper-metal"),
                unavailable_reason(
                    has_metal,
                    "Metal対応GPUが検出されませんでした",
                    if cfg!(feature = "whisper-metal") {
                        "Metalを利用できます"
                    } else {
                        "whisper-metal featureなしでビルドされています"
                    },
                ),
            ),
            capability(
                SpeechBackend::WhisperCppCuda,
                has_cuda,
                cfg!(feature = "whisper-cuda"),
                unavailable_reason(
                    has_cuda,
                    "CUDA対応GPUが検出されませんでした",
                    if cfg!(feature = "whisper-cuda") {
                        "CUDAを利用できます"
                    } else {
                        "whisper-cuda featureなしでビルドされています"
                    },
                ),
            ),
            capability(
                SpeechBackend::OpenvinoNpu,
                has_openvino_npu,
                true,
                unavailable_reason(
                    has_openvino_npu,
                    "OpenVINO対応NPUが検出されませんでした",
                    "worker起動時にOpenVINO NPU runtimeを検証します",
                ),
            ),
            capability(
                SpeechBackend::OpenvinoGpu,
                has_openvino_gpu,
                true,
                unavailable_reason(
                    has_openvino_gpu,
                    "OpenVINO対応GPUが検出されませんでした",
                    "worker起動時にOpenVINO GPU runtimeを検証します",
                ),
            ),
        ],
        translation_backends: vec![
            capability(TranslationBackend::Disabled, true, true, None),
            capability(TranslationBackend::Mock, true, true, None),
            capability(
                TranslationBackend::Ctranslate2Cpu,
                true,
                true,
                Some("worker起動時にCTranslate2 CPU runtimeを検証します"),
            ),
            capability(
                TranslationBackend::Ctranslate2Cuda,
                has_cuda,
                true,
                unavailable_reason(
                    has_cuda,
                    "CUDA対応GPUが検出されませんでした",
                    "worker起動時にCTranslate2 CUDA runtimeを検証します",
                ),
            ),
        ],
    }
}

fn capability<T>(
    backend: T,
    available: bool,
    implemented: bool,
    reason: Option<&str>,
) -> BackendCapability<T> {
    BackendCapability {
        backend,
        available,
        implemented,
        reason: reason.map(str::to_owned),
    }
}

fn unavailable_reason(
    hardware_available: bool,
    unavailable: &'static str,
    pending: &'static str,
) -> Option<&'static str> {
    Some(if hardware_available {
        pending
    } else {
        unavailable
    })
}

#[cfg(windows)]
fn detect_platform_accelerators(profile: &mut HardwareProfile) {
    match run_powershell_json(
        "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,PNPDeviceID | ConvertTo-Json -Compress",
    ) {
        Ok(value) => {
            for item in json_items(&value) {
                let name = json_string(item, "Name").unwrap_or_else(|| "Unknown GPU".into());
                let lower = name.to_ascii_lowercase();
                let vendor = if lower.contains("nvidia") {
                    "NVIDIA"
                } else if lower.contains("intel") {
                    "Intel"
                } else if lower.contains("amd") || lower.contains("radeon") {
                    "AMD"
                } else {
                    "Unknown"
                };
                profile.gpus.push(GpuProfile {
                    name,
                    vendor: vendor.into(),
                    dedicated_memory_mb: json_u64(item, "AdapterRAM")
                        .map(|bytes| bytes / 1_048_576),
                    supports_cuda: vendor == "NVIDIA",
                    supports_metal: false,
                    supports_openvino: vendor == "Intel",
                });
            }
        }
        Err(error) => profile.detection_warnings.push(error),
    }

    match run_powershell_json(
        "Get-CimInstance Win32_PnPEntity | Where-Object { $_.Name -match 'NPU|Neural|AI Boost' } | Select-Object Name,Manufacturer | ConvertTo-Json -Compress",
    ) {
        Ok(value) => {
            for item in json_items(&value) {
                let name = json_string(item, "Name").unwrap_or_else(|| "Unknown NPU".into());
                let vendor = json_string(item, "Manufacturer").unwrap_or_else(|| {
                    if name.to_ascii_lowercase().contains("intel") {
                        "Intel".into()
                    } else {
                        "Unknown".into()
                    }
                });
                profile.npus.push(NpuProfile {
                    supports_openvino: vendor.to_ascii_lowercase().contains("intel")
                        || name.to_ascii_lowercase().contains("intel"),
                    name,
                    vendor,
                });
            }
        }
        Err(error) => profile.detection_warnings.push(error),
    }
}

#[cfg(windows)]
fn run_powershell_json(script: &str) -> Result<Value, String> {
    let output = Command::new("powershell.exe")
        .args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ])
        .output()
        .map_err(|error| {
            format!("PowerShellによるハードウェア検出を開始できませんでした: {error}")
        })?;

    if !output.status.success() {
        return Err(format!(
            "PowerShellによるハードウェア検出に失敗しました: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Ok(Value::Array(Vec::new()));
    }
    serde_json::from_str(trimmed)
        .map_err(|error| format!("PowerShellの検出結果を解析できませんでした: {error}"))
}

#[cfg(target_os = "macos")]
fn detect_platform_accelerators(profile: &mut HardwareProfile) {
    match Command::new("system_profiler")
        .args(["SPDisplaysDataType", "-json"])
        .output()
    {
        Ok(output) if output.status.success() => {
            match serde_json::from_slice::<Value>(&output.stdout) {
                Ok(value) => {
                    let mut names = Vec::new();
                    collect_display_names(&value, &mut names);
                    names.sort();
                    names.dedup();
                    for name in names {
                        profile.gpus.push(GpuProfile {
                            name,
                            vendor: "Apple".into(),
                            dedicated_memory_mb: None,
                            supports_cuda: false,
                            supports_metal: true,
                            supports_openvino: false,
                        });
                    }
                }
                Err(error) => profile.detection_warnings.push(format!(
                    "system_profilerの結果を解析できませんでした: {error}"
                )),
            }
        }
        Ok(output) => profile.detection_warnings.push(format!(
            "system_profilerによるGPU検出に失敗しました: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )),
        Err(error) => profile
            .detection_warnings
            .push(format!("system_profilerを開始できませんでした: {error}")),
    }

    match Command::new("sysctl")
        .args(["-n", "hw.optional.arm64"])
        .output()
    {
        Ok(output)
            if output.status.success() && String::from_utf8_lossy(&output.stdout).trim() == "1" =>
        {
            profile.npus.push(NpuProfile {
                name: "Apple Neural Engine".into(),
                vendor: "Apple".into(),
                supports_openvino: false,
            });
        }
        Ok(_) => {}
        Err(error) => profile.detection_warnings.push(format!(
            "sysctlによるApple Silicon検出を開始できませんでした: {error}"
        )),
    }

    if profile.gpus.is_empty() && profile.architecture == "aarch64" {
        profile.gpus.push(GpuProfile {
            name: "Apple Silicon GPU".into(),
            vendor: "Apple".into(),
            dedicated_memory_mb: None,
            supports_cuda: false,
            supports_metal: true,
            supports_openvino: false,
        });
    }
}

#[cfg(target_os = "macos")]
fn collect_display_names(value: &Value, names: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, value) in map {
                if matches!(key.as_str(), "sppci_model" | "chipset_model") {
                    if let Some(name) = value.as_str() {
                        names.push(name.into());
                    }
                } else {
                    collect_display_names(value, names);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_display_names(item, names);
            }
        }
        _ => {}
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
fn detect_platform_accelerators(_profile: &mut HardwareProfile) {}

#[cfg(windows)]
fn json_items(value: &Value) -> Vec<&Value> {
    match value {
        Value::Array(items) => items.iter().collect(),
        Value::Object(_) => vec![value],
        _ => Vec::new(),
    }
}

#[cfg(windows)]
fn json_string(value: &Value, key: &str) -> Option<String> {
    value.get(key)?.as_str().map(ToOwned::to_owned)
}

#[cfg(windows)]
fn json_u64(value: &Value, key: &str) -> Option<u64> {
    let value = value.get(key)?;
    value
        .as_u64()
        .or_else(|| value.as_i64().and_then(|number| u64::try_from(number).ok()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_profile() -> HardwareProfile {
        HardwareProfile {
            os: "windows".into(),
            architecture: "x86_64".into(),
            cpu_name: "Test CPU".into(),
            logical_cores: 16,
            total_memory_mb: 32_768,
            available_memory_mb: 24_000,
            is_on_battery: Some(false),
            gpus: vec![GpuProfile {
                name: "NVIDIA GeForce RTX".into(),
                vendor: "NVIDIA".into(),
                dedicated_memory_mb: Some(16_384),
                supports_cuda: true,
                supports_metal: false,
                supports_openvino: false,
            }],
            npus: Vec::new(),
            detection_warnings: Vec::new(),
        }
    }

    #[test]
    fn capability_matrix_marks_detected_cuda_as_available() {
        let matrix = build_capabilities(&synthetic_profile());
        let cuda = matrix
            .speech_backends
            .iter()
            .find(|item| item.backend == SpeechBackend::WhisperCppCuda)
            .unwrap();

        assert!(cuda.available);
        assert_eq!(cuda.implemented, cfg!(feature = "whisper-cuda"));
    }

    #[test]
    fn capability_matrix_explains_missing_npu() {
        let matrix = build_capabilities(&synthetic_profile());
        let npu = matrix
            .speech_backends
            .iter()
            .find(|item| item.backend == SpeechBackend::OpenvinoNpu)
            .unwrap();

        assert!(!npu.available);
        assert!(npu.reason.as_deref().unwrap().contains("検出されません"));
    }
}
