//! 音频模块对外的契约（trait）。

/// 拉取式音频源：向 `out` 写入一帧 16kHz mono f32，返回实际写入的采样数。
/// 返回 < out.len() 表示流暂时无数据或已结束。
pub trait AudioSource {
    fn next_frame(&mut self, out: &mut [f32]) -> usize;
    /// 丢弃当前积压的采集数据（启动前清空陈旧音频，避免管线快进处理）。默认无操作。
    fn flush(&mut self) {}
}

/// 推送式音频输出：播放一段 16kHz mono f32 PCM。
pub trait AudioSink {
    fn write(&mut self, pcm: &[f32]);
    /// 暂停并保留设备队列与播放位置。返回 false 时由管线保存未播 PCM。
    fn pause(&mut self) -> bool { false }
    fn resume(&mut self) {}
    /// 异步设备仍有音频排队时，整轮不能提前结束。
    fn is_playing(&self) -> bool { false }
    /// 立即停止播放（打断用）。默认空实现。
    fn stop(&mut self) {}
}
