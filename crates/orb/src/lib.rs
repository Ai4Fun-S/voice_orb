//! 语音球可视化契约（trait）。
//!
//! 只定义状态/点击事件，不依赖具体 webview/引擎，与 M8（pipeline）解耦原则一致。

/// 语音球的五态，与 pipeline 状态一一对应。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrbState {
    Sleep,
    Awake,
    Listening,
    Thinking,
    Speaking,
}

/// 用户点击语音球产生的动作。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrbClick {
    /// 唤醒（等价说唤醒词）。
    Wake,
    /// 打断（等价 barge-in）。
    Interrupt,
    /// 关闭应用：让管线优雅退出（清理子进程等资源）。
    Shutdown,
    /// 取消唤醒：回到 Sleep（思考/说话中先打断清理）。
    CancelWake,
    /// 停止当前语音回合，并用请求 ID 确认文本模式可以启动。
    PrepareText(String),
    /// 将已完成的文字回合加入对话历史。
    TextCompleted { user: String, assistant: String },
}
