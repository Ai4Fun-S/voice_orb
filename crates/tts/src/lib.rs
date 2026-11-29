//! 语音合成（Qwen3-TTS，通过 llama-server 的 `/tts` 端点）。

use std::io::Read;

use base64::Engine as _;
use logging::{log_error, log_warn};

/// 语音合成契约（trait）。
pub trait Synthesizer {
    /// 输出采样率（Hz）。
    fn sample_rate(&self) -> u32;
    /// 文本 → PCM（mono f32，采样率见 `sample_rate`）。
    fn synth(&mut self, text: &str) -> Vec<f32>;

    /// 流式合成：把 PCM 分块产出（`on_chunk` 每块调用一次），首块延迟更低。
    /// `should_cancel` 在每块合成前调用，返回 true 则提前停止（用于打断取消旧句）。
    /// 默认退化为一次性 `synth`（单块）。
    fn synth_stream<F, C>(&mut self, text: &str, mut on_chunk: F, should_cancel: C)
    where
        F: FnMut(&[f32]) + 'static,
        C: Fn() -> bool + 'static,
    {
        // 单块合成没有输出时可安全重试一次；已有音频绝不重复提交。
        for attempt in 0..2 {
            if should_cancel() {
                return;
            }
            let pcm = self.synth(text);
            if should_cancel() {
                return;
            }
            if !pcm.is_empty() {
                on_chunk(&pcm);
                return;
            }
            if attempt == 0 {
                log_warn!("tts", "合成未返回音频，重试当前句");
            }
        }
    }
}

/// Qwen3-TTS（llama.cpp 版）：通过 llama-server 的 `/tts` 端点合成。
/// 输出 24kHz mono f32。
pub struct QwenTts {
    url: String,
    lang: String,
    speaker_ref_b64: Option<String>,
    agent: ureq::Agent,
}

impl QwenTts {
    /// `base_url`：跑 Qwen3-TTS 的 llama-server 地址（如 http://127.0.0.1:8081）。
    /// `speaker_ref_path`：参考音色 WAV 路径（声音克隆用，保证音色一致）；可传 None。
    pub fn new(base_url: &str, speaker_ref_path: Option<&str>) -> Self {
        let speaker_ref_b64 = speaker_ref_path.and_then(|p| match std::fs::read(p) {
            Ok(bytes) => Some(base64::engine::general_purpose::STANDARD.encode(bytes)),
            Err(e) => {
                log_error!("tts", "读取参考音色失败（{p}）: {e}");
                None
            }
        });
        // 有界等待：避免 TTS 服务半开连接时 read 永久阻塞（审计 P0-1）
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(std::time::Duration::from_millis(500))
            .timeout_read(std::time::Duration::from_secs(25))
            .timeout_write(std::time::Duration::from_secs(2))
            .build();
        Self {
            url: format!("{}/tts", base_url.trim_end_matches('/')),
            lang: "zh".to_string(),
            speaker_ref_b64,
            agent,
        }
    }
}

impl Synthesizer for QwenTts {
    fn sample_rate(&self) -> u32 {
        24_000
    }

    fn synth(&mut self, text: &str) -> Vec<f32> {
        let mut body = serde_json::json!({ "input": text, "lang": self.lang, "seed": 42 });
        if let Some(ref_b64) = &self.speaker_ref_b64 {
            body["speaker_ref_b64"] = serde_json::json!(ref_b64);
        }
        let resp = match self.agent.post(&self.url).send_json(body) {
            Ok(r) => r,
            Err(e) => {
                log_error!("tts", "QwenTTS 请求失败: {e}");
                return Vec::new();
            }
        };
        let mut bytes = Vec::new();
        if let Err(e) = resp.into_reader().read_to_end(&mut bytes) {
            log_error!("tts", "QwenTTS 响应读取失败: {e}");
            return Vec::new();
        };
        // 解析 WAV（llama.cpp 默认 16-bit PCM）
        let cursor = std::io::Cursor::new(bytes);
        let reader = match hound::WavReader::new(cursor) {
            Ok(r) => r,
            Err(e) => {
                log_error!("tts", "QwenTTS WAV 解析失败: {e}");
                return Vec::new();
            }
        };
        let spec = reader.spec();
        let channels = spec.channels as usize;
        if spec.sample_rate != self.sample_rate() || channels == 0 {
            log_error!("tts", "QwenTTS 返回意外音频格式 {spec:?}");
            return Vec::new();
        }
        let samples: Result<Vec<f32>, _> = match spec.sample_format {
            hound::SampleFormat::Int => reader
                .into_samples::<i16>()
                .map(|sample| sample.map(|s| s as f32 / 32768.0))
                .collect(),
            hound::SampleFormat::Float => reader.into_samples::<f32>().collect(),
        };
        let samples = match samples {
            Ok(samples) => samples,
            Err(e) => {
                log_error!("tts", "QwenTTS WAV 采样读取失败: {e}");
                return Vec::new();
            }
        };
        // 多声道下混为 mono
        let mut samples: Vec<f32> = if channels == 1 {
            samples
        } else {
            samples
                .chunks(channels)
                .map(|c| c.iter().sum::<f32>() / c.len() as f32)
                .collect()
        };
        // 去掉首尾静音：非标点硬切处相邻块要无缝衔接（连续）；标点处的停顿由
        // pipeline 的 next_pause_ms 单独插入，不在块内保留静音。
        let frame = (self.sample_rate() / 100) as usize;
        let audible = |block: &[f32]| {
            block.iter().map(|v| v * v).sum::<f32>() > block.len() as f32 * 0.000_001
        };
        if let Some(first) = samples.chunks(frame).position(audible) {
            let last = samples.chunks(frame).enumerate().rev()
                .find(|(_, block)| audible(block)).map_or(first, |(i, _)| i);
            samples.truncate((last + 1) * frame);
            // 留 1 帧（10ms）余量：避免首音低能量起始（辅音起音）被整帧裁掉
            samples.drain(..first.saturating_sub(1) * frame);
        }
        // 峰值归一化到 0.9（Qwen3-TTS 输出偏小，归一化保证音量一致）
        // 但逐块独立 peak 归一化会让块间响度跳变（实测 RMS 0.158~0.217，差 ~37%）：
        // 改成「RMS 归一化 + 峰值限幅」，块与块响度一致，音频更连贯。
        let rms = (samples.iter().map(|v| v * v).sum::<f32>() / samples.len().max(1) as f32).sqrt();
        if rms > 1e-6 {
            let gain = 0.15 / rms;
            for v in samples.iter_mut() {
                *v *= gain;
            }
            let peak = samples.iter().fold(0f32, |m, &v| m.max(v.abs()));
            if peak > 0.95 {
                let limit = 0.95 / peak;
                for v in samples.iter_mut() {
                    *v *= limit;
                }
            }
        }
        // 句首 5ms 渐入：平滑硬起音，改善首音清晰度（配合重采样器跨句复用消除 FFT 冷启动瞬态）
        let fade = (self.sample_rate() as usize * 5 / 1000).max(1);
        for (i, v) in samples.iter_mut().take(fade).enumerate() {
            *v *= (i + 1) as f32 / fade as f32;
        }
        samples
    }
}
