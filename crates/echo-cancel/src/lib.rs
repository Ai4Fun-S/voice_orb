//! 回声消除：封装纯 Rust WebRTC AEC3（`aec3` crate）。
//!
//! full-duplex 模型：先 `set_render`（待播放 TTS = 远端参考），
//! 再 `process_capture`（麦克风采集 = 近端），输出干净语音。

use aec3::nodes::audio::AudioFormat;
use aec3::pipelines::linear::{self, LinearPipeline};

/// 回声消除器契约（trait）。
pub trait EchoCanceller {
    /// 喂入待播放的远端参考（TTS PCM，16kHz mono f32）。可任意长度，内部按 10ms 分帧。
    fn set_render(&mut self, far_end: &[f32]);
    /// 处理麦克风采集（近端，16kHz mono f32），返回回声消除后的干净语音。
    fn process_capture(&mut self, near_end: &[f32]) -> Vec<f32>;
    /// 一次处理同一帧，返回 `(完整输出, 线性回声消除输出)`。
    ///
    /// 线性输出只做回声路径减法（`mic − ĥ·render`），未过残余回声/噪声抑制：
    /// 它保留了近端低能量辅音（ch/x/h/W 等），回声已被线性滤波器消掉。
    /// 完整输出还会过 NS/后处理，会把低能量辅音误当噪声/残余回声吃掉。
    ///
    /// 无线性输出的实现默认只返回完整输出、线性输出为空。
    fn process_capture_dual(&mut self, near_end: &[f32]) -> (Vec<f32>, Vec<f32>) {
        (self.process_capture(near_end), Vec::new())
    }
    /// 重置内部状态（重建滤波器，重新收敛延迟）。默认无操作。
    fn reset(&mut self) {}
    /// 更新 render→capture 延时估计（ms）。默认无操作。
    fn set_delay_ms(&mut self, _delay_ms: i32) {}
}

/// aec3（WebRTC AEC3 纯 Rust 移植）封装配置。
#[derive(Clone, Debug)]
pub struct AecConfig {
    pub sample_rate: u32,
    pub channels: u16,
    pub initial_delay_ms: i32,
    pub enable_noise_suppression: bool,
    pub enable_gain_controller2: bool,
    pub enable_high_pass_filter: bool,
    pub export_linear_output: bool,
}

impl Default for AecConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            channels: 1,
            // render（TTS PCM）→ 麦克风回声的实际延时 ≈ rodio 缓冲 + 声卡 + 喇叭 + 空气。
            // 真实设备实测（aec_device_test）：白噪声/扫频/语音三路信号的回声峰值都落在 ~960ms，
            // 不是早期注释里的 100–290ms（那是被 400ms 搜索上限截断的误判）。
            // 初值给到 950ms，让 AEC 免去从 150ms 一路追到 960ms 的 ~1s 收敛期；延时估计器仍会微调。
            initial_delay_ms: 950,
            // AGC2 会把 AEC 后的残余回声误当人声放大到饱和（RMS 飙到 1.2+），导致 Speaking 阶段
            // 被自己的回声误打断。关闭它，改由 pipeline 的 pre_gain（AEC 后统一软件增益）补偿低增益。
            enable_noise_suppression: true,
            enable_gain_controller2: false,
            enable_high_pass_filter: true,
            // 导出线性回声消除输出（未过 NS/残余回声抑制），供打断回灌保留近端辅音。
            export_linear_output: true,
        }
    }
}

/// aec3（WebRTC AEC3 纯 Rust 移植）封装。
pub struct Aec3EchoCanceller {
    pipeline: LinearPipeline,
    cfg: AecConfig,
    frame_size: usize,
    render_pending: Vec<f32>,
    capture_pending: Vec<f32>,
    scratch: Vec<f32>,
}

impl Aec3EchoCanceller {
    fn build_pipeline(cfg: &AecConfig) -> anyhow::Result<(LinearPipeline, usize)> {
        let format = AudioFormat::ten_ms(cfg.sample_rate, cfg.channels);
        let pipeline = linear::builder(format, format)
            .initial_delay_ms(cfg.initial_delay_ms)
            .enable_noise_suppression(cfg.enable_noise_suppression)
            .enable_gain_controller2(cfg.enable_gain_controller2)
            .enable_high_pass_filter(cfg.enable_high_pass_filter)
            .export_linear_output(cfg.export_linear_output)
            .build()
            .map_err(|e| anyhow::anyhow!("aec3 build failed: {e:?}"))?;
        Ok((pipeline, format.sample_count()))
    }

    /// `config.sample_rate`：16k/32k/48k（内部 10ms 分帧）；`initial_delay_ms`：render→capture 延迟初值。
    pub fn new(config: &AecConfig) -> anyhow::Result<Self> {
        let (pipeline, frame_size) = Self::build_pipeline(config)?;
        Ok(Self {
            pipeline,
            cfg: config.clone(),
            frame_size,
            render_pending: Vec::new(),
            capture_pending: Vec::new(),
            scratch: vec![0f32; frame_size],
        })
    }

    pub fn frame_size(&self) -> usize {
        self.frame_size
    }
}

impl EchoCanceller for Aec3EchoCanceller {
    fn set_delay_ms(&mut self, delay_ms: i32) {
        let _ = self.pipeline.set_delay_ms(delay_ms);
    }

    fn reset(&mut self) {
        // 重建滤波器，丢弃旧的延迟估计/回声路径模型
        if let Ok((pipeline, _)) = Self::build_pipeline(&self.cfg) {
            self.pipeline = pipeline;
            self.render_pending.clear();
            self.capture_pending.clear();
        }
    }

    fn set_render(&mut self, far_end: &[f32]) {
        self.render_pending.extend_from_slice(far_end);
        while self.render_pending.len() >= self.frame_size {
            let frame: Vec<f32> = self.render_pending.drain(..self.frame_size).collect();
            let _ = self.pipeline.handle_render_frame(&frame);
        }
    }

    fn process_capture(&mut self, near_end: &[f32]) -> Vec<f32> {
        self.process_capture_dual(near_end).0
    }

    fn process_capture_dual(&mut self, near_end: &[f32]) -> (Vec<f32>, Vec<f32>) {
        self.capture_pending.extend_from_slice(near_end);
        let mut out = Vec::with_capacity(near_end.len());
        let mut linear = Vec::with_capacity(near_end.len());
        while self.capture_pending.len() >= self.frame_size {
            let frame: Vec<f32> = self.capture_pending.drain(..self.frame_size).collect();
            // 返回 false 时 scratch 已填静音（AEC 尚未收敛对齐），同样追加
            let _ = self
                .pipeline
                .process_capture_frame(&frame, &mut self.scratch)
                .unwrap_or(false);
            // 防御：把 NaN/Inf 归零，避免污染下游 VAD/KWS/ASR
            for v in self.scratch.iter_mut() {
                if !v.is_finite() {
                    *v = 0.0;
                }
            }
            out.extend_from_slice(&self.scratch);
            // 线性回声消除输出（未过 NS/残余回声抑制），逐帧与完整输出 lockstep。
            let mut lin = match self.pipeline.try_pull_linear_output() {
                Ok(Some(packet)) => packet.payload().samples().to_vec(),
                _ => vec![0.0f32; self.frame_size],
            };
            for v in &mut lin {
                if !v.is_finite() {
                    *v = 0.0;
                }
            }
            linear.extend_from_slice(&lin);
        }
        (out, linear)
    }
}

