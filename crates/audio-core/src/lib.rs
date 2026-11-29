//! 音频底座：麦克风采集、扬声器播放、重采样，统一到 16kHz mono f32。

pub mod capture;
pub mod playback;
pub mod resample;
pub mod traits;

pub use capture::MicCapture;
pub use playback::Speaker;
pub use resample::{resample, StreamingResampler};
pub use traits::{AudioSink, AudioSource};
