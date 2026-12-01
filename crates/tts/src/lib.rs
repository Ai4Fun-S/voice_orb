//! 语音合成（Qwen3-TTS，通过 llama-server 的 `/tts` 端点）。

use base64::Engine as _;
use logging::log_error;

/// 语音合成契约（trait）。
pub trait Synthesizer {
    /// 输出采样率（Hz）。
    fn sample_rate(&self) -> u32;
    /// 文本 → PCM（mono f32，采样率见 `sample_rate`）。
    fn synth(&mut self, text: &str) -> Vec<f32>;
}

/// Qwen3-TTS（llama.cpp 版）：通过 llama-server 的 `/tts` 端点合成。
/// 输出 24kHz mono f32。
pub struct QwenTts {
    url: String,
    lang: String,
    speaker_ref_b64: Option<String>,
    speaker_ref_text: Option<String>,
    client: reqwest::blocking::Client,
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
        // 只设连接超时（快速失败），不设 total timeout——total timeout 会截断流式响应。
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(std::time::Duration::from_millis(500))
            .build()
            .expect("failed to build HTTP client");
        Self {
            url: format!("{}/tts", base_url.trim_end_matches('/')),
            lang: "zh".to_string(),
            speaker_ref_b64,
            speaker_ref_text: None,
            client,
        }
    }

    /// 设置参考音色的转写文本。Qwen3-TTS 的 in-context 声音克隆需要「参考音频 + 其转写」，
    /// 提供更一致、更贴近参考的音色；不设则退化为仅用 speaker embedding 克隆（音色可能漂移）。
    pub fn set_speaker_ref_text(&mut self, text: &str) {
        self.speaker_ref_text = (!text.trim().is_empty()).then(|| text.trim().to_string());
    }
}

impl Synthesizer for QwenTts {
    fn sample_rate(&self) -> u32 {
        24_000
    }

    fn synth(&mut self, text: &str) -> Vec<f32> {
        // 根据合成文本语言动态选择 lang：英文文本用 en，否则用默认 zh。
        let lang: &str = if is_english(text) { "en" } else { &self.lang };
        let mut body = serde_json::json!({ "input": text, "lang": lang, "seed": 42 });
        if let Some(ref_b64) = &self.speaker_ref_b64 {
            body["speaker_ref_b64"] = serde_json::json!(ref_b64);
        }
        if let Some(ref_text) = &self.speaker_ref_text {
            body["speaker_ref_text"] = serde_json::json!(ref_text);
        }
        let resp = match self.client.post(&self.url).json(&body).send() {
            Ok(r) => r,
            Err(e) => {
                log_error!("tts", "QwenTTS 请求失败: {e}");
                return Vec::new();
            }
        };
        let bytes = match resp.bytes() {
            Ok(b) => b.to_vec(),
            Err(e) => {
                log_error!("tts", "QwenTTS 响应读取失败: {e}");
                return Vec::new();
            }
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

/// 判断文本是否以英文为主（用于选择 TTS 的 lang 参数）。
fn is_english(text: &str) -> bool {
    let cjk = text.chars().filter(|&c| matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF)).count();
    let ascii = text.chars().filter(|c| c.is_ascii_alphabetic()).count();
    cjk < 2 && ascii > 0
}
