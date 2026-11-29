//! 重采样（rubato FFT 重采样封装）。
//!
//! - `resample(from, to, pcm)`：一次性重采样任意长度 PCM（纯逻辑，可单测）。
//! - `StreamingResampler`：有状态流式重采样，供采集/播放实时使用。

use rubato::{FftFixedInOut, Resampler};

/// 一次性重采样：`from` Hz → `to` Hz，mono f32。
pub fn resample(from: u32, to: u32, pcm: &[f32]) -> Vec<f32> {
    if from == to {
        return pcm.to_vec();
    }
    let mut rs = StreamingResampler::new(from, to);
    let mut out = rs.process(pcm);
    out.extend(rs.finish());
    out
}

/// 有状态流式重采样器。
pub struct StreamingResampler {
    inner: FftFixedInOut<f32>,
    in_frames: usize,
    pending: Vec<f32>,
    in_chunk: Vec<Vec<f32>>,
    out_chunk: Vec<Vec<f32>>,
}

impl StreamingResampler {
    pub fn new(from: u32, to: u32) -> Self {
        assert!(from > 0 && to > 0, "invalid sample rates {from}/{to}");
        // FFT 重采样每块 256 帧（约 5.3ms@48k），小块高频产出，减少麦克风欠载
        let inner = FftFixedInOut::<f32>::new(from as usize, to as usize, 256, 1)
            .expect("failed to construct FftFixedInOut resampler");
        let in_frames = inner.input_frames_next();
        let out_frames = inner.output_frames_next();
        Self {
            inner,
            in_frames,
            pending: Vec::new(),
            in_chunk: vec![vec![0f32; in_frames]],
            out_chunk: vec![vec![0f32; out_frames]],
        }
    }

    /// 喂入一段输入采样，返回所有已可用的输出采样。
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        self.pending.extend_from_slice(input);
        let mut out = Vec::new();
        let consumed = self.pending.len() / self.in_frames * self.in_frames;
        for chunk in self.pending[..consumed].chunks_exact(self.in_frames) {
            self.in_chunk[0].copy_from_slice(chunk);
            let (_in_used, n_out) = self
                .inner
                .process_into_buffer(&self.in_chunk, &mut self.out_chunk, None)
                .expect("resample process failed");
            out.extend_from_slice(&self.out_chunk[0][..n_out]);
        }
        self.pending.drain(..consumed);
        out
    }

    /// 冲刷尾部残余（末尾补零）。
    pub fn finish(&mut self) -> Vec<f32> {
        let mut out = Vec::new();
        if !self.pending.is_empty() {
            let mut chunk = vec![0f32; self.in_frames];
            chunk[..self.pending.len()].copy_from_slice(&self.pending);
            self.in_chunk[0].copy_from_slice(&chunk);
            let (_in_used, n_out) = self
                .inner
                .process_into_buffer(&self.in_chunk, &mut self.out_chunk, None)
                .expect("resample process failed");
            out.extend_from_slice(&self.out_chunk[0][..n_out]);
            self.pending.clear();
        }
        out
    }
}

