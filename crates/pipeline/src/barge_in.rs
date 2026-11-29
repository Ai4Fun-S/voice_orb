//! 打断（barge-in）检测器状态机。
//!
//! 照搬 rs-genai `BargeInDetector` 范式，仅在 Speaking 阶段评估：
//!
//! ```text
//! Idle ──语音(第1帧)──► Ducked{1}          （Duck：TTS 降音量，可逆）
//! Ducked{f} ──连续语音──► f+1
//!           └─达到 min_speech_frames ─► Idle + Interrupt（硬停）
//! Ducked{f} ──中途静音──► Idle + Restore   （误触发恢复）
//! ```
//!
//! 当 `min_speech_frames <= 1` 时走 legacy 直断（第 1 帧即 Interrupt，无 Duck 阶段）。

/// 打断检测器状态。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BargeInState {
    Idle,
    Ducked { frames: usize },
}

/// 每帧喂入后产生的事件。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BargeInEvent {
    None,
    /// 确认打断（硬停 TTS）。
    Interrupt,
}

/// 打断检测器（纯逻辑，可单测）。
pub struct BargeInDetector {
    state: BargeInState,
    min_speech_frames: usize,
}

impl BargeInDetector {
    pub fn new(min_speech_frames: usize) -> Self {
        Self {
            state: BargeInState::Idle,
            min_speech_frames: min_speech_frames.max(1),
        }
    }

    pub fn state(&self) -> BargeInState {
        self.state
    }

    /// 调整确认所需帧数（每帧调用）。调小后，已累计的帧数若已达标，下一帧语音即打断；
    /// 调大后，当前已累计的帧数继续有效，只是还要再说满更多帧。
    pub fn set_min_speech_frames(&mut self, n: usize) {
        self.min_speech_frames = n.max(1);
    }

    /// 当前确认所需帧数（诊断日志用）。
    pub fn min_speech_frames(&self) -> usize {
        self.min_speech_frames
    }

    /// 喂入一帧的语音判定（true=检测到语音），返回事件。
    pub fn on_frame(&mut self, is_speech: bool) -> BargeInEvent {
        match self.state {
            BargeInState::Idle => {
                if !is_speech {
                    return BargeInEvent::None;
                }
                if self.min_speech_frames <= 1 {
                    // legacy 直断
                    self.state = BargeInState::Idle;
                    BargeInEvent::Interrupt
                } else {
                    self.state = BargeInState::Ducked { frames: 1 };
                    BargeInEvent::None
                }
            }
            BargeInState::Ducked { frames } => {
                if is_speech {
                    let f = frames + 1;
                    if f >= self.min_speech_frames {
                        self.state = BargeInState::Idle;
                        BargeInEvent::Interrupt
                    } else {
                        self.state = BargeInState::Ducked { frames: f };
                        BargeInEvent::None
                    }
                } else {
                    self.state = BargeInState::Idle;
                    BargeInEvent::None
                }
            }
        }
    }

    /// 相位切换时复位（进入/离开 Speaking）。
    pub fn reset(&mut self) {
        self.state = BargeInState::Idle;
    }
}

