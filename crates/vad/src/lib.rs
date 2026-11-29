//! 语音活动检测（Silero VAD，sherpa-onnx）。

use sherpa_onnx::{SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};

/// VAD 契约（trait）。
pub trait Vad {
    /// 喂入 16kHz mono f32 采样。
    fn accept(&mut self, samples: &[f32]);
    /// 当前是否正在检测到语音（用于打断检测，低延迟）。
    fn is_speech(&self) -> bool;
    /// 重置内部状态（进入新阶段时清掉残留语音）。
    fn reset(&mut self);
}

/// Silero VAD 封装。
pub struct SileroVad {
    vad: VoiceActivityDetector,
}

impl SileroVad {
    pub fn new(
        model_path: &str,
        sample_rate: i32,
        threshold: f32,
        min_silence_duration: f32,
        min_speech_duration: f32,
    ) -> anyhow::Result<Self> {
        let mut silero = SileroVadModelConfig::default();
        silero.model = Some(model_path.to_string());
        silero.threshold = threshold;
        silero.min_silence_duration = min_silence_duration;
        silero.min_speech_duration = min_speech_duration;
        let config = VadModelConfig {
            silero_vad: silero,
            ten_vad: Default::default(),
            sample_rate,
            num_threads: 1,
            provider: Some("cpu".to_string()),
            debug: false,
        };
        let vad = VoiceActivityDetector::create(&config, 30.0)
            .ok_or_else(|| anyhow::anyhow!("Silero VAD 创建失败"))?;
        Ok(Self { vad })
    }
}

impl Vad for SileroVad {
    fn accept(&mut self, samples: &[f32]) {
        self.vad.accept_waveform(samples);
        // 上层消费 detected() 做实时判断，已经结束的语音段可立即释放。
        while !self.vad.is_empty() {
            self.vad.pop();
        }
    }

    fn is_speech(&self) -> bool {
        self.vad.detected()
    }

    fn reset(&mut self) {
        self.vad.reset();
    }
}

