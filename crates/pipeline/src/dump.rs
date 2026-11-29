//! 打断音频转储（诊断用）：把打断前后的音频写成 WAV，供人工试听与离线复评。
//!
//! 默认不启用（零开销）。由 `Pipeline::set_dump_dir(Some(dir))` 开启，
//! 桌面壳在环境变量 `VOICE_ORB_DUMP=1` 时开启。
//!
//! 每次语音打断写一组文件到 `<dir>/<时间戳>_<序号>/`：
//! - `pre_raw.wav` / `pre_clean.wav` / `pre_render.wav`：打断前 1.5s（原始麦克风 / AEC 输出 / TTS 参考）
//! - `post_raw.wav` / `post_clean.wav`：打断后到端点（识别完成 / 丢弃 / 超时）
//! - `meta.txt`：打断延迟、回灌时长、回声门数值、被打断的句子、识别文本

use std::path::Path;

/// 写 16-bit PCM 单声道 WAV（样本裁剪到 [-1, 1]）。
pub fn write_wav(path: &Path, sample_rate: u32, samples: &[f32]) -> std::io::Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(io_err)?;
    for &s in samples {
        let v = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        w.write_sample((v * i16::MAX as f32) as i16).map_err(io_err)?;
    }
    w.finalize().map_err(io_err)
}

/// hound 的错误统一转成 io::Error（IO 错误原样透出，其余包成 Other）。
fn io_err(e: hound::Error) -> std::io::Error {
    match e {
        hound::Error::IoError(e) => e,
        other => std::io::Error::other(other.to_string()),
    }
}
