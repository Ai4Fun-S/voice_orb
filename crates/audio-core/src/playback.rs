//! 扬声器播放（rodio）。

use rodio::{OutputStream, OutputStreamHandle, Sink};

use logging::{log_debug, log_error, log_info};

use crate::traits::AudioSink;

/// 扬声器输出。`write` 追加播放；替换 `Sink` 即中断上一段。
pub struct Speaker {
    _stream: OutputStream,
    handle: OutputStreamHandle,
    sample_rate: u32,
    sink: Option<Sink>,
}

impl Speaker {
    pub fn new(sample_rate: u32) -> anyhow::Result<Self> {
        let (stream, handle) = OutputStream::try_default()?;
        log_info!("audio-core", "扬声器已初始化 @{sample_rate}Hz（默认输出设备）");
        Ok(Self {
            _stream: stream,
            handle,
            sample_rate,
            sink: None,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// 立即停止当前播放。
    pub fn stop(&mut self) {
        if self.sink.take().is_some() {
            log_debug!("audio-core", "扬声器停止当前播放");
        }
    }

    /// 阻塞直到当前播放结束。
    pub fn wait(&self) {
        if let Some(sink) = &self.sink {
            sink.sleep_until_end();
        }
    }
}

impl AudioSink for Speaker {
    fn is_playing(&self) -> bool {
        self.sink.as_ref().is_some_and(|sink| !sink.empty())
    }

    fn pause(&mut self) -> bool {
        if let Some(sink) = &self.sink {
            sink.pause();
        }
        true
    }

    fn resume(&mut self) {
        if let Some(sink) = &self.sink {
            sink.play();
        }
    }

    fn write(&mut self, pcm: &[f32]) {
        if pcm.is_empty() {
            return;
        }
        let dur = pcm.len() as f32 / self.sample_rate as f32;
        let peak = pcm.iter().fold(0f32, |m, &v| m.max(v.abs()));
        log_info!(
            "audio-core",
            "扬声器播放: {dur:.2}s, {} 采样, 峰值={:.3}",
            pcm.len(),
            peak
        );
        // 追加到当前 Sink 队列（复用已有 Sink），保持播放连续，避免每句新建 Sink 造成
        // 播放断裂 + AEC 参考失准（句边界回声瞬态/误打断的根因）。打断时由 stop() 整体丢弃。
        let sink = match self.sink.take() {
            Some(sink) => sink,
            None => match Sink::try_new(&self.handle) {
                Ok(sink) => sink,
                Err(e) => {
                    log_error!("audio-core", "创建 rodio sink 失败: {e}");
                    return;
                }
            },
        };
        let source = rodio::buffer::SamplesBuffer::new(1, self.sample_rate, pcm.to_vec());
        sink.append(source);
        self.sink = Some(sink);
    }

    fn stop(&mut self) {
        // 覆写 trait 默认空实现：真正丢弃 rodio Sink 停止播放（打断时立即静音）。
        Speaker::stop(self);
    }
}
