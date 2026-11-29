//! 麦克风采集（cpal），输出 16kHz mono f32。

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use std::collections::VecDeque;
use std::sync::mpsc;
use std::time::Instant;

use logging::{log_debug, log_info, log_warn};

use crate::resample::StreamingResampler;
use crate::traits::AudioSource;

/// 麦克风采集源。内部把任意原生格式/采样率统一为 `target_rate` Hz mono f32。
pub struct MicCapture {
    rx: mpsc::Receiver<Vec<f32>>,
    _stream: cpal::Stream,
    native_rate: u32,
    target_rate: u32,
    resampler: Option<StreamingResampler>,
    pending: VecDeque<f32>,
    frames_seen: u64,
    last_full_frame: Instant,
    last_underrun_log: Option<Instant>,
}

impl MicCapture {
    /// 打开默认输入设备，输出 `target_rate` Hz mono f32。
    pub fn new(target_rate: u32) -> anyhow::Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| anyhow::anyhow!("没有默认输入设备"))?;
        let device_name = device.name().unwrap_or_else(|_| "<未知设备>".to_string());
        let supported = device.default_input_config()?;
        let native_rate = supported.sample_rate().0;
        let config = supported.config();
        let sample_format = supported.sample_format();
        let channels = config.channels as usize;

        let (tx, rx) = mpsc::channel::<Vec<f32>>();
        let stream =
            build_input_stream(&device, &config, sample_format, channels, tx).map_err(|e| {
                anyhow::anyhow!(
                    "打开麦克风失败（{device_name}）: {e}\n\
                     请检查：① Windows 设置→隐私→麦克风 是否允许「桌面应用」访问；② 是否有其它程序独占占用麦克风；③ 设备是否被禁用"
                )
            })?;
        stream.play()?;
        log_info!(
            "audio-core",
            "麦克风已打开: {device_name}, 原生 {native_rate}Hz/{channels}ch/{sample_format:?} -> 输出 {target_rate}Hz mono f32"
        );

        let resampler = if native_rate != target_rate {
            Some(StreamingResampler::new(native_rate, target_rate))
        } else {
            None
        };

        Ok(Self {
            rx,
            _stream: stream,
            native_rate,
            target_rate,
            resampler,
            pending: VecDeque::new(),
            frames_seen: 0,
            last_full_frame: Instant::now(),
            last_underrun_log: None,
        })
    }
}

impl AudioSource for MicCapture {
    fn next_frame(&mut self, out: &mut [f32]) -> usize {
        // 补充原始采样，直到足够填满一帧或流中断
        while self.pending.len() < out.len() {
            match self.rx.try_recv() {
                Ok(samples) => {
                    let mono: Vec<f32> = match &mut self.resampler {
                        Some(rs) => rs.process(&samples),
                        None => samples,
                    };
                    self.pending.extend(mono);
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
        // 只返回完整帧（不够就返回 0 让调用方等待），避免残缺帧导致 AEC 的
        // render/capture 速率不一致而失步。
        if self.pending.len() < out.len() {
            let now = Instant::now();
            let should_log = self
                .last_underrun_log
                .map(|t| now.duration_since(t).as_secs_f32() >= 1.0)
                .unwrap_or(true);
            if should_log && now.duration_since(self.last_full_frame).as_millis() >= 250 {
                log_warn!(
                    "audio-core",
                    "麦克风欠载：{}/{} 采样未凑满一帧（设备静音或被占用？）",
                    self.pending.len(),
                    out.len()
                );
                self.last_underrun_log = Some(now);
            }
            return 0;
        }
        for slot in out.iter_mut() {
            *slot = self.pending.pop_front().unwrap_or(0.0);
        }
        self.last_full_frame = Instant::now();
        self.frames_seen += 1;
        if self.frames_seen % 100 == 0 {
            let rms = (out.iter().map(|v| v * v).sum::<f32>() / out.len() as f32).sqrt();
            log_debug!(
                "audio-core",
                "麦克风存活: {} 帧，本帧RMS={:.4}",
                self.frames_seen,
                rms
            );
        }
        out.len()
    }

    fn flush(&mut self) {
        // 清空采集积压（模型加载期间采到的陈旧音频），避免管线启动时快进处理
        while self.rx.try_recv().is_ok() {}
        self.pending.clear();
        if self.native_rate != self.target_rate {
            self.resampler = Some(StreamingResampler::new(self.native_rate, self.target_rate));
        }
        self.last_full_frame = Instant::now();
        self.frames_seen = 0;
        self.last_underrun_log = None;
        log_info!("audio-core", "麦克风缓冲已清空（flush）");
    }
}

fn build_input_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    sample_format: SampleFormat,
    channels: usize,
    tx: mpsc::Sender<Vec<f32>>,
) -> anyhow::Result<cpal::Stream> {
    let err_fn = |err| eprintln!("音频采集错误: {err:?}");
    let stream = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            config,
            move |data: &[f32], _| {
                let mono = downmix_f32(data, channels);
                let _ = tx.send(mono);
            },
            err_fn,
            None,
        )?,
        SampleFormat::I16 => device.build_input_stream(
            config,
            move |data: &[i16], _| {
                let mono = downmix_i16(data, channels);
                let _ = tx.send(mono);
            },
            err_fn,
            None,
        )?,
        SampleFormat::U16 => device.build_input_stream(
            config,
            move |data: &[u16], _| {
                let mono = downmix_u16(data, channels);
                let _ = tx.send(mono);
            },
            err_fn,
            None,
        )?,
        SampleFormat::I32 => device.build_input_stream(
            config,
            move |data: &[i32], _| {
                let mono = data
                    .chunks(channels)
                    .map(|f| f.iter().map(|&s| s as f32 / i32::MAX as f32).sum::<f32>() / channels as f32)
                    .collect();
                let _ = tx.send(mono);
            },
            err_fn,
            None,
        )?,
        other => anyhow::bail!("不支持的采样格式: {other:?}"),
    };
    Ok(stream)
}

fn downmix_f32(data: &[f32], channels: usize) -> Vec<f32> {
    if channels == 1 {
        return data.to_vec();
    }
    data.chunks(channels)
        .map(|f| f.iter().sum::<f32>() / channels as f32)
        .collect()
}

fn downmix_i16(data: &[i16], channels: usize) -> Vec<f32> {
    let scale = 1.0 / i16::MAX as f32;
    data.chunks(channels)
        .map(|f| f.iter().map(|&s| s as f32 * scale).sum::<f32>() / channels as f32)
        .collect()
}

fn downmix_u16(data: &[u16], channels: usize) -> Vec<f32> {
    let scale = 1.0 / 32768.0;
    data.chunks(channels)
        .map(|f| {
            f.iter()
                .map(|&s| (s as f32 - 32768.0) * scale)
                .sum::<f32>()
                / channels as f32
        })
        .collect()
}
