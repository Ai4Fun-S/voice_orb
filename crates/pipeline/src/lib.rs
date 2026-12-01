//! 顶层编排：状态机（Sleep/Awake/Listening/Thinking/Speaking）+ 打断（barge-in）。
//!
//! 只依赖各模块的 trait，不依赖具体引擎；测试用 mock 实现。

pub mod barge_in;
pub mod dump;

use std::collections::VecDeque;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use audio_core::{AudioSink, AudioSource};
use asr::{Partial, Transcriber};
use echo_cancel::EchoCanceller;
use futures_util::StreamExt;
use agent::{Brain, Msg};
use logging::{log_debug, log_info, log_warn};
use orb::OrbClick;
use tts::Synthesizer;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio_util::sync::CancellationToken;
use vad::Vad;
use wake_word::WakeWordDetector;

use barge_in::{BargeInDetector, BargeInEvent};

/// AEC 没收敛且正在播放（分不清人声 / 回声）时，打断需要的连续确认帧数（150ms）。
/// 漏出的回声成段一般只有 60–100ms；基础版靠 370ms 确认期不被打断，代价是真人打断也慢。
const BARGE_IN_UNCERTAIN_FRAMES: usize = 15;

/// 顶层状态机。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Sleep,
    Awake,
    Listening,
    Thinking,
    Speaking,
}

/// 管线对外事件（测试/观测用）。
#[derive(Clone, Debug)]
pub enum PipelineEvent {
    Wake { keyword: String },
    TextReady { request_id: String, history: Vec<Msg> },
    State(State),
    AsrPartial(String),
    AsrFinal(String),
    SpeakStart(String),
    SpeakEnd,
    SpeakFailed,
    Interrupt,
    /// 当前采集音频频带（0..1 归一化）：low/mid/high 频带能量，all 总音量
    AudioBands { low: f32, mid: f32, high: f32, all: f32 },
    /// 当前 TTS 播放音频频带（0..1 归一化）
    SpeakAudioBands { low: f32, mid: f32, high: f32, all: f32 },
}

/// 播放结束后续喂静音参考给 AEC 的帧数（0.5s），冲刷尾部回声，不立即旁路。
const AEC_FLUSH_FRAMES: usize = 50;
/// 对话历史保留的最大消息条数（≈最近 6 轮 user/assistant）。
const MAX_HISTORY_MSGS: usize = 12;

/// 打断回灌上限：从人声起点回灌，最多回看 1.25s（125 帧 @10ms）。
/// 真实录音里句首词和后面可能隔着 ~200ms 停顿（如 "Which…Chinese"），0.6s 会漏掉句首词。
const BARGE_IN_REWIND_FRAMES: usize = 125;
/// 回声门窗口：200ms（20 帧）长窗归一化互相关。
const GATE_WIN_FRAMES: usize = 20;
/// 打断前每帧快照保留时长：1.5s（150 帧）。
const ROLL_FRAMES: usize = 150;
/// 句首起播冷却：AEC 尚未收敛，TTS 回声会漏成「近端人声」误触发快路径（fast_interrupt/暂缓播放）。
/// 每句起播后前 N 帧内只保留带确认帧数的慢路径，等 AEC 收敛（实测收敛需 ~300ms）。
const PLAYBACK_START_COOL_FRAMES: usize = 40;

#[derive(Clone, Debug)]
pub struct PipelineConfig {
    /// 内部采样率（16k）。
    pub sample_rate: u32,
    /// 每帧采样数（10ms = 160@16k）。
    pub frame_size: usize,
    /// 打断判定：连续语音帧数阈值。
    pub min_speech_frames: usize,
    /// Listening 静音超时帧数（端点，仅在用户开口后开始计）。
    pub silence_timeout_frames: usize,
    /// Listening 唤醒后一直未开口的超时帧数（回到睡眠）。
    pub no_speech_timeout_frames: usize,
    /// 旁路 AEC 时（睡眠/聆听）的软件增益，补偿低麦克风增益。
    pub pre_gain: f32,
    /// 进入聆听后的宽限期帧数（跳过唤醒词/TTS 尾部回声，避免误触发 VAD/ASR）。
    pub grace_frames: usize,
    /// 回答结束后（Speaking→Listening）的宽限期帧数，跳过 TTS 尾部回声/房间混响。
    pub post_tts_grace_frames: usize,
    /// 回答开始后的打断冷却帧数（避开句首起播爆音）。
    pub barge_in_cooldown_frames: usize,
    /// 打断的能量门限（AEC 后 RMS 绝对阈值）。
    /// 实测：AEC 正常时回声残留 ~0.001，AEC 周期性失准时回声 ~0.014；真人说话 ~0.03–0.11。
    /// 取 0.025：比 0.03 略敏感（轻微调高打断灵敏度），仍高于 0.014 回声尖峰，不会误触发。
    pub barge_in_min_rms: f32,
    /// 是否启用语音打断（barge-in）。
    pub enable_barge_in: bool,
    /// render→capture 的初始延时估计（ms），用于回声门对齐。
    /// 真实设备（rodio+cpal+USB 设备缓冲）实测 ~960ms；仿真测试房间回声只有 ~60ms。
    pub initial_delay_ms: i32,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            frame_size: 160,
            // 60ms 连续语音即判打断：配合专用快速 VAD（min_speech 0.06s），
            // 用户开口后约 130ms 内停 TTS；回声由相关性门 + 能量门挡住。
            min_speech_frames: 6,
            silence_timeout_frames: 60, // 0.6s 静音判端点（避免句中停顿被误判说完）
            no_speech_timeout_frames: 18_000, // 唤醒后 3 分钟未开口自动回待唤醒（Sleep）
            pre_gain: 2.0,
            grace_frames: 15, // 0.15s 宽限（只跳过确认音起始，不吞用户紧接着说的话）
            post_tts_grace_frames: 50, // 0.5s：只跳过最紧的尾音，不吞用户紧接着说的话
            // 0.1s 冷却：只在本轮回答的首句设置（跳过起播瞬态），后续句不再重置——
            // 旧实现每句重置 300ms，用户在句首插话会被完全忽略，句首的字全丢。
            barge_in_cooldown_frames: 10,
            barge_in_min_rms: 0.025,
            enable_barge_in: true, // 启用语音打断（AEC 已工作，能量门限区分回声）
            initial_delay_ms: 950, // 真实设备实测回声延时 ~960ms
        }
    }
}

pub struct Pipeline<S, A, E, V, K, T, B, TS>
where
    S: AudioSource + 'static,
    A: AudioSink + 'static,
    E: EchoCanceller + 'static,
    V: Vad + 'static,
    K: WakeWordDetector + 'static,
    T: Transcriber + 'static,
    B: Brain + 'static,
    TS: Synthesizer + Send + 'static,
{
    source: S,
    sink: A,
    aec: E,
    vad: V,
    kws: K,
    asr: T,
    brain: B,
    cfg: PipelineConfig,
    _tts: PhantomData<TS>, // TS 只在 new() 里用于启动 worker，这里占位

    // TTS worker（异步合成，不阻塞音频循环）
    tts_tx: std::sync::mpsc::Sender<(u64, String)>,
    tts_pcm_rx: std::sync::mpsc::Receiver<(u64, Vec<f32>, bool)>,
    tts_epoch: Arc<AtomicU64>,
    tts_outstanding: usize,
    tts_failed: bool,
    /// 当前句是否已开始流式入队（用于把句文本挂在首个分块上）。
    tts_in_sentence: bool,

    // LLM token 通道（None 表示流结束）
    llm_rx: UnboundedReceiver<Option<String>>,

    // 运行时状态
    state: State,
    silence: usize,
    speech_started: bool,
    no_speech: usize,
    grace_remaining: usize,
    barge_in_cooldown: usize,
    /// 句首起播冷却剩余帧数：冷却内禁止 fast_interrupt / 暂缓播放（避免 AEC 未收敛时回声误触发）。
    playback_cool_remaining: usize,
    /// 打断前每帧快照（原始麦克风 / AEC 输出 / render）+ 人声候选标志，最近 1.5s。
    /// 打断时从这里「从人声起点」回灌给新 ASR，而不是固定回灌最后 0.5s。
    roll: VecDeque<RollFrame>,
    /// 回声门的 render 历史（覆盖预录窗口及最大回声延迟的 TTS PCM，按帧与 `render_energy` 对齐）。
    render_roll: VecDeque<f32>,
    /// `render_roll` 每帧能量，一一对应。
    render_energy: VecDeque<f32>,
    /// 回声门：200ms 长窗归一化互相关 + 能量盈余判定（内部持有原始/AEC 输出历史）。
    gate: EchoGate,
    /// 最近一帧回声门输出（诊断日志 / 打断日志用）。
    last_gate: GateOut,
    /// 专用快速 VAD（只用于打断判定，起步比端点 VAD快约 190ms）；None 时退回主 VAD。
    fast_vad: Option<Box<dyn Vad + Send>>,
    /// 声学打断先静音，等端点确认后再取消旧轮。
    reply_paused: bool,
    voice_hold: usize,
    /// 回灌时触顶（回看窗口无法覆盖更早的音频），句首很可能不完整。
    head_truncated: bool,
    /// 被打断的句子文本（传给 LLM 做上下文提示）。
    interrupted_text: String,
    /// 打断音频转储（默认关闭）。
    dump: AudioDump,
    /// 回答结束后的回声压制剩余帧数（此窗口内回声判定更严格）。
    echo_suppress_frames: usize,
    history: Vec<Msg>,
    last_user_text: String,
    /// ASR 最近一次非空的部分识别结果（识别为空时兜底）。
    last_partial: String,
    llm_text: String,
    llm_pending: bool,
    llm_cancel: Option<CancellationToken>,
    barge_in: BargeInDetector,
    /// 播放结束后继续用静音参考喂 AEC 的剩余帧数（冲刷尾部回声）。
    aec_flush: usize,
    render_queue: VecDeque<f32>,
    last_spoken: String,
    submitted_chunks: usize,
    next_pause_ms: usize,
    playback_false_alarm: bool,
    pending_tts: VecDeque<(Vec<f32>, Option<String>)>,
    /// 已开始播放的句子拼接（打断时写历史用）。
    spoken_text: String,
    /// 与每个句子一一对应的文本（首个分块入队时 pop，挂到 pending_tts 的 Some(text) 上）。
    queued_texts: VecDeque<String>,
    waiting_synthesis: VecDeque<(String, String)>,
    sentence_buf: String,
    speak_started: bool,
    // 性能计时：每轮问答各阶段耗时（用于分析/优化执行效率）
    t_voice_onset: Option<Instant>,
    t_asr_final: Option<Instant>,
    t_llm_first_token: Option<Instant>,
    t_tts_first_audio: Option<Instant>,
}

impl<S, A, E, V, K, T, B, TS> Pipeline<S, A, E, V, K, T, B, TS>
where
    S: AudioSource + 'static,
    A: AudioSink + 'static,
    E: EchoCanceller + 'static,
    V: Vad + 'static,
    K: WakeWordDetector + 'static,
    T: Transcriber + 'static,
    B: Brain + 'static,
    TS: Synthesizer + Send + 'static,
{
    pub fn new(
        source: S,
        sink: A,
        aec: E,
        vad: V,
        kws: K,
        asr: T,
        brain: B,
        tts: TS,
        cfg: PipelineConfig,
    ) -> Self {
        let min_speech_frames = cfg.min_speech_frames;
        let tts_rate = tts.sample_rate();
        let playback_rate = cfg.sample_rate;
        // 回声门延时初值与 AEC 的延时初值保持一致
        let gate = EchoGate::new(
            cfg.frame_size,
            cfg.sample_rate,
            GATE_WIN_FRAMES,
            cfg.initial_delay_ms,
            cfg.pre_gain,
        );

        // TTS worker 线程：底层流式异步合成，避免阻塞音频循环（合成耗时 ~数百 ms）
        let (tts_tx, tts_rx) = std::sync::mpsc::channel::<(u64, String)>();
        let (tts_pcm_tx, tts_pcm_rx) = std::sync::mpsc::channel::<(u64, Vec<f32>, bool)>();
        // 共享「当前 epoch」：打断时 +1，worker 在合成回调里发现 epoch 变了就提前停止，
        // 让旧句不再独占 worker 合成完才接新句。
        let tts_epoch = Arc::new(AtomicU64::new(0));
        let worker_epoch = tts_epoch.clone();
        std::thread::spawn(move || {
            let mut tts = tts;
            while let Ok((epoch, text)) = tts_rx.recv() {
                if worker_epoch.load(Ordering::Relaxed) != epoch {
                    continue;
                }
                // 伪流式：整句非流式合成，一次返回完整 PCM（内部已 trim 首尾静音 + RMS 归一化 + 淡入）。
                // 单块提交，无分块 HTTP 流式开销；句间响度由统一 RMS 归一化保证一致。
                let pcm = tts.synth(&text);
                // 打断后合成才结束：丢弃陈旧结果，不让旧句音频混入新一轮
                if worker_epoch.load(Ordering::Relaxed) != epoch {
                    continue;
                }
                // 24k -> 16k 一次性重采样（整句一次，避免逐块 FFT 冷启动瞬态）
                let pcm = if tts_rate != playback_rate {
                    audio_core::resample(tts_rate, playback_rate, &pcm)
                } else {
                    pcm
                };
                if !pcm.is_empty() {
                    let _ = tts_pcm_tx.send((epoch, pcm, false));
                }
                // is_final = true：本句合成完毕标记（空 pcm），drain_tts 据此推进下一句
                if tts_pcm_tx.send((epoch, Vec::new(), true)).is_err() {
                    break;
                }
            }
        });

        // LLM token 通道（None 表示流结束），音频循环用 try_recv 非阻塞消费
        let (_, llm_rx) = tokio::sync::mpsc::unbounded_channel::<Option<String>>();

        Self {
            source,
            sink,
            aec,
            vad,
            kws,
            asr,
            brain,
            cfg,
            _tts: PhantomData,
            tts_tx,
            tts_pcm_rx,
            tts_epoch,
            tts_outstanding: 0,
            tts_failed: false,
            tts_in_sentence: false,
            llm_rx,
            state: State::Sleep,
            silence: 0,
            speech_started: false,
            no_speech: 0,
            grace_remaining: 0,
            barge_in_cooldown: 0,
            playback_cool_remaining: 0,
            roll: VecDeque::new(),
            render_roll: VecDeque::new(),
            render_energy: VecDeque::new(),
            gate,
            last_gate: GateOut::default(),
            fast_vad: None,
            reply_paused: false,
            voice_hold: 0,
            head_truncated: false,
            interrupted_text: String::new(),
            dump: AudioDump::default(),
            echo_suppress_frames: 0,
            history: Vec::new(),
            last_user_text: String::new(),
            last_partial: String::new(),
            llm_text: String::new(),
            llm_pending: false,
            llm_cancel: None,
            barge_in: BargeInDetector::new(min_speech_frames),
            aec_flush: 0,
            render_queue: VecDeque::new(),
            last_spoken: String::new(),
            submitted_chunks: 0,
            next_pause_ms: 0,
            playback_false_alarm: false,
            pending_tts: VecDeque::new(),
            spoken_text: String::new(),
            queued_texts: VecDeque::new(),
            waiting_synthesis: VecDeque::new(),
            sentence_buf: String::new(),
            speak_started: false,
            t_voice_onset: None,
            t_asr_final: None,
            t_llm_first_token: None,
            t_tts_first_audio: None,
        }
    }

    /// 设置专用快速 VAD（仅打断判定用）。不设置则退回主 VAD（测试/最小装配）。
    pub fn set_fast_vad(&mut self, vad: Option<Box<dyn Vad + Send>>) {
        self.fast_vad = vad;
    }

    /// 设置打断音频转储目录（`Some` 即开启；每次打断写 pre/post 两组 WAV + meta.txt）。
    pub fn set_dump_dir(&mut self, dir: Option<std::path::PathBuf>) {
        self.dump.dir = dir;
    }

    /// 运行管线（不 spawn，由调用方在当前线程驱动/或 spawn_local）。
    /// 事件通过 `events` 上报。无语音球点击输入。
    pub async fn run(self, events: UnboundedSender<PipelineEvent>) {
        let (_, control_rx) = tokio::sync::mpsc::unbounded_channel();
        self.run_loop(events, control_rx).await;
    }

    /// 带语音球点击输入的运行（`control_rx` 接收 `OrbClick`：唤醒/打断）。
    pub async fn run_with_control(
        self,
        events: UnboundedSender<PipelineEvent>,
        control_rx: UnboundedReceiver<OrbClick>,
    ) {
        self.run_loop(events, control_rx).await;
    }

    fn emit(&self, events: &UnboundedSender<PipelineEvent>, ev: PipelineEvent) {
        let _ = events.send(ev);
    }

    fn set_state(&mut self, events: &UnboundedSender<PipelineEvent>, state: State) {
        if self.state == state {
            return;
        }
        self.state = state;
        log_info!("pipeline", "状态 -> {state:?}");
        self.emit(events, PipelineEvent::State(state));
    }

    /// 唤醒（等价说唤醒词）。
    fn do_wake(&mut self, events: &UnboundedSender<PipelineEvent>, keyword: String) {
        log_info!("pipeline", "唤醒: {keyword}");
        self.emit(events, PipelineEvent::Wake { keyword });
        self.set_state(events, State::Awake);
        // 记录本轮起点，重置各阶段计时
        self.t_voice_onset = None;
        self.t_asr_final = None;
        self.t_llm_first_token = None;
        self.t_tts_first_audio = None;
        self.reset_turn_flags();
    }

    /// 清除打断轮次相关标记（新唤醒 / 回答结束 / 回睡眠时调用）。
    fn reset_turn_flags(&mut self) {
        self.head_truncated = false;
    }

    fn discard_reply(&mut self) {
        self.reply_paused = false;
        self.voice_hold = 0;
        self.sink.stop();
        if let Some(c) = &self.llm_cancel {
            c.cancel();
        }
        self.llm_cancel = None;
        self.llm_pending = false;
        self.llm_rx.close();
        while self.llm_rx.try_recv().is_ok() {}
        // 丢弃在途 TTS 合成：epoch+1 会让 worker 的取消回调提前停掉旧句合成，
        // 陈旧 PCM 后续也会被 epoch 检查丢弃
        self.tts_epoch.fetch_add(1, Ordering::Relaxed);
        self.tts_outstanding = 0;
        self.tts_in_sentence = false;
        // 打断 = 完全停止，丢弃剩余音频（不续播）
        self.render_queue.clear();
        self.pending_tts.clear();
        self.next_pause_ms = 0;
        self.submitted_chunks = 0;
        // 记录开始播放过的句子；最后一句可能尚未播完。
        self.last_spoken.clone_from(&self.spoken_text);
        let spoken = std::mem::take(&mut self.spoken_text);
        self.queued_texts.clear();
        self.waiting_synthesis.clear();
        self.llm_text.clear();
        self.sentence_buf.clear();
        self.speak_started = false;
        self.echo_suppress_frames = 0;
        if spoken.is_empty() {
            // 一句都没播出去：这条 user 作废，回滚
            if self.history.last().map(|m| m.role.as_str()) == Some("user") {
                self.history.pop();
            }
        } else {
            self.history.push(Msg {
                role: "assistant".into(),
                content: format!("{spoken}（此回答被用户打断）"),
            });
        }
        self.trim_history();

    }

    fn trim_history(&mut self) {
        let excess = self.history.len().saturating_sub(MAX_HISTORY_MSGS);
        self.history.drain(..excess);
    }

    fn pause_audio(&mut self) {
        if self.sink.pause() {
            return;
        }
        self.sink.stop();
        self.submitted_chunks = 0;
        if !self.render_queue.is_empty() {
            let tail = std::mem::take(&mut self.render_queue).into();
            self.pending_tts.push_front((tail, None));
        }
    }

    fn interrupt(&mut self, events: &UnboundedSender<PipelineEvent>, acoustic: bool) {
        let from_thinking = self.state == State::Thinking;
        self.interrupted_text.clone_from(&self.spoken_text);
        if acoustic {
            self.reply_paused = true;
            if self.voice_hold == 0 {
                self.pause_audio();
            }
            self.voice_hold = 0;
        } else {
            self.discard_reply();
        }
        self.barge_in.reset();
        // 不重置 AEC：保留已收敛的回声路径估计，让 TTS 尾音在 flush 期间被继续消除；
        // 一旦 reset 会进入重新收敛期，打断后的尾音回漏会污染用户打断语音，识别率下降。
        // 打断后继续喂 40 帧静音 render，让尾音在 AEC 里消掉再旁路
        self.aec_flush = 40;
        self.emit(events, PipelineEvent::Interrupt);
        self.vad.reset();
        if let Some(fv) = &mut self.fast_vad {
            fv.reset();
        }

        // —— ASR 回灌：从「当前这段人声的起点」回灌，而不是固定回灌最后 0.5s ——
        // 旧实现回灌的 0.5s 恰好是 AEC 没消掉的叠话段（用户句首 + TTS 残留等音量），
        // 新 ASR 流从混叠段起笔，句首字被污染（「成都」→「成功」「兰州」或丢失）。
        self.asr.begin_interruption();
        self.last_partial.clear();
        let frame_ms = self.cfg.frame_size as u64 * 1000 / self.cfg.sample_rate as u64;
        // 回灌起点 = VAD 候选 ∪ 能量证据（见 `rewind_onset`）。VAD 候选只从 VAD 报人声那一刻才有，
        // 能量证据把起点前移到真实开口处。
        let n = self.roll.len();
        let floor = self
            .roll
            .iter()
            .map(|f| f.rms)
            .fold(f32::INFINITY, f32::min);
        let (onset, hit_cap) = rewind_onset(&self.roll, floor, self.cfg.barge_in_min_rms);
        let vad_onset = speech_onset(
            &self.roll.iter().map(|f| f.candidate).collect::<Vec<_>>(),
            15,
            BARGE_IN_REWIND_FRAMES,
            3,
        )
        .0;
        let mut onset_ms = 0u64;
        let mut rewind_ms = 0u64;
        let mut speech_before = false;
        let start = match onset {
            Some(o) => {
                speech_before = true;
                onset_ms = (n - vad_onset.unwrap_or(o)) as u64 * frame_ms;
                // 起点前多带 400ms，保证首字起始辅音完整
                Some(o.saturating_sub(40).max(n.saturating_sub(BARGE_IN_REWIND_FRAMES)))
            }
            // 思考期点击打断：没有 TTS 叠话，回灌最近 0.5s（用户可能边说边点击）
            None if from_thinking => Some(n.saturating_sub(50)),
            None => None,
        };
        if let Some(s) = start {
            rewind_ms = (n - s) as u64 * frame_ms;
            let mut pcm = Vec::with_capacity((n - s) * self.cfg.frame_size);
            // 起播后 AEC 尚在收敛，线性输出会把扬声器的前几个词重新放大。
            log_debug!("pipeline", "回灌直达回声路径={:?}", self.gate.direct_path);
            let starting_playback = self.roll.iter().position(|f| rms_of(&f.render) > 0.005)
                .is_some_and(|first| n - first < BARGE_IN_REWIND_FRAMES);
            for (index, f) in self.roll.iter().enumerate().skip(s) {
                // 高相关直达回声可用有符号增益还原。保留同帧内与参考无关的近端声音。
                if let Some((lag, gain)) = self.gate.direct_path {
                    let behind = (n - index) * self.cfg.frame_size + lag;
                    if let Some(offset) = self.render_roll.len().checked_sub(behind) {
                        let reference = self.render_roll.iter().skip(offset).take(f.raw.len());
                        let residual: Vec<_> = f.raw.iter().zip(reference)
                            .map(|(mic, far)| (mic - gain * far) * self.cfg.pre_gain).collect();
                        let raw_rms = rms_of(&f.raw) * self.cfg.pre_gain;
                        let residual_rms = rms_of(&residual);
                        if residual.len() == f.raw.len() && residual_rms <= raw_rms * 1.03 {
                            if residual_rms < 0.025 * raw_rms {
                                pcm.resize(pcm.len() + residual.len(), 0.0);
                            } else {
                                pcm.extend(residual);
                            }
                            continue;
                        }
                    }
                }
                // NS/残余回声抑制会把低能量辅音（ch/x/h/W/Is 等）误当噪声/回声吃掉：
                // 线性输出（只做回声路径减法，未过 NS）明显高于 clean，说明后处理吃掉了近端信号。
                // 这种帧改回灌线性输出，保住句首辅音且已去回声；AEC 收敛后 clean 更干净，继续用 clean。
                if f.raw_echo > 0.92 && !f.clear_near_speech {
                    pcm.resize(pcm.len() + f.clean.len(), 0.0);
                } else if !starting_playback && rms_of(&f.linear) > f.rms {
                    pcm.extend_from_slice(&f.linear);
                } else {
                    pcm.extend_from_slice(&f.clean);
                }
            }
            if !pcm.is_empty() {
                self.last_partial = self.asr.stream(&pcm).text;
                // 首个解码窗口通常长于开口确认窗口。保留声学起点，并给端点 VAD 同一段上下文。
                self.vad.accept(&pcm);
            }
        }
        let gate = self.last_gate;
        let energy_onset_ms = onset.map(|o| (n - o) as u64 * frame_ms).unwrap_or(0);
        log_info!(
            "pipeline",
            "barge_in: 开口→打断={onset_ms}ms 回灌={rewind_ms}ms 句首触顶={} ncc_clean={:.2} ncc_tail={:.2} ncc_raw={:.2} 能量盈余={} erle={:.0}dB 确认={}帧",
            speech_before && hit_cap,
            gate.ncc_clean,
            gate.ncc_tail,
            gate.ncc_raw,
            gate.energy_excess,
            gate.erle_db,
            self.barge_in.min_speech_frames(),
        );
        if speech_before {
            let meta = format!(
                "开口→打断={onset_ms}ms 能量起点={energy_onset_ms}ms 回灌={rewind_ms}ms 句首触顶={}\nncc_clean={:.3} ncc_tail={:.3} ncc_raw={:.3} 能量盈余={} erle={:.0}dB\n被打断的句子: {}\n",
                hit_cap,
                gate.ncc_clean,
                gate.ncc_tail,
                gate.ncc_raw,
                gate.energy_excess,
                gate.erle_db,
                self.interrupted_text
            );
            self.dump.begin(self.cfg.sample_rate, &self.roll, meta);
        }
        self.head_truncated = speech_before && hit_cap;
        self.roll.clear();
        // 打断前就在说话 → 端点逻辑立即生效（否则用户已说完的话要等下一次开口才出结果）
        self.speech_started = speech_before;
        self.t_voice_onset = onset.and_then(|o| Instant::now().checked_sub(std::time::Duration::from_millis((n - o) as u64 * frame_ms)));
        self.no_speech = 0;
        self.silence = 0;
        // 不再设宽限期：旧的 5 帧 `continue` 会在用户正在说的词中间挖掉 50ms
        self.grace_remaining = 0;
        self.set_state(events, State::Listening);
    }

    fn resume_reply(&mut self, events: &UnboundedSender<PipelineEvent>) {
        self.reply_paused = false;
        self.sink.resume();
        self.playback_false_alarm = true;
        self.barge_in.reset();
        if let Some(vad) = &mut self.fast_vad {
            vad.reset();
        }
        self.barge_in_cooldown = self.cfg.barge_in_cooldown_frames;
        self.grace_remaining = 0;
        self.roll.clear();
        self.set_state(events, State::Speaking);
        log_info!("pipeline", "插话为空或回声，继续播放剩余回答");
    }

    /// 取消唤醒：从任意非 Sleep 状态回到 Sleep（思考/说话中先打断清理）。
    fn do_sleep(&mut self, events: &UnboundedSender<PipelineEvent>) {
        if self.state == State::Sleep {
            return;
        }
        log_info!("pipeline", "取消唤醒，回 Sleep（当前 {:?}）", self.state);
        if self.reply_paused || matches!(self.state, State::Thinking | State::Speaking) {
            // 停 TTS / 取消 LLM / 丢弃在途 token 与音频，并回滚或写入历史
            self.discard_reply();
        } else {
            self.sink.stop(); // 停掉唤醒确认音
        }
        self.vad.reset();
        if let Some(fv) = &mut self.fast_vad {
            fv.reset();
        }
        self.dump.finish(self.cfg.sample_rate, "sleep", "");
        self.asr.reset();
        self.last_partial.clear();
        self.speech_started = false;
        self.no_speech = 0;
        self.silence = 0;
        self.reset_turn_flags();
        self.set_state(events, State::Sleep);
    }

    /// 取上轮 assistant 的回答文本（用于回声过滤）。
    fn last_assistant_text(&self) -> Option<&str> {
        (!self.last_spoken.is_empty()).then_some(self.last_spoken.as_str())
    }

    async fn run_loop(
        mut self,
        events: UnboundedSender<PipelineEvent>,
        mut control_rx: UnboundedReceiver<OrbClick>,
    ) {
        self.emit(&events, PipelineEvent::State(State::Sleep));
        // 启动前清空麦克风积压（模型加载期间采到的陈旧音频），避免快进处理
        self.source.flush();
        let mut frame = vec![0f32; self.cfg.frame_size];
        let mut frame_count: usize = 0;
        let mut aec_active = false;
        // 实时节拍：按采样率计算每帧时长，锁到墙钟，避免忙等/欠载/快进
        let frame_duration =
            Duration::from_secs_f64(self.cfg.frame_size as f64 / self.cfg.sample_rate as f64);
        let mut next_due = Instant::now();
        let loop_start = Instant::now();

        log_info!(
            "pipeline",
            "管线启动: {}Hz, 帧={} 采样, min_speech={}帧, 静音端点={}帧, pre_gain={}",
            self.cfg.sample_rate,
            self.cfg.frame_size,
            self.cfg.min_speech_frames,
            self.cfg.silence_timeout_frames,
            self.cfg.pre_gain
        );

        loop {
            // —— 实时节拍：等到下一帧应到时刻；落后则连续处理追赶（不 reset 节拍）——
            let now = Instant::now();
            if next_due > now {
                tokio::time::sleep(next_due - now).await;
            }

            // 处理语音球点击
            while let Ok(click) = control_rx.try_recv() {
                match click {
                    OrbClick::Wake if self.state == State::Sleep => {
                        self.do_wake(&events, "点击唤醒".to_string());
                    }
                    OrbClick::Interrupt if matches!(self.state, State::Speaking | State::Thinking) => {
                        self.interrupt(&events, false);
                    }
                    OrbClick::Shutdown => {
                        log_info!("pipeline", "收到关闭信号，管线退出");
                        return;
                    }
                    OrbClick::CancelWake => {
                        self.do_sleep(&events);
                    }
                    OrbClick::PrepareText(request_id) => {
                        self.do_sleep(&events);
                        self.emit(&events, PipelineEvent::TextReady { request_id, history: self.history.clone() });
                    }
                    OrbClick::TextCompleted { user, assistant } => {
                        self.history.push(Msg { role: "user".into(), content: user });
                        self.history.push(Msg { role: "assistant".into(), content: assistant });
                        self.trim_history();
                    }
                    _ => {}
                }
            }

            let n = self.source.next_frame(&mut frame);
            let captured = n != 0;
            let n = if captured {
                n
            } else {
                // 普通采集抖动留给设备补帧。持续断流时仍按墙钟推进回复与播放队列。
                if !(matches!(self.state, State::Thinking | State::Speaking) || self.reply_paused)
                    || next_due.elapsed() < Duration::from_millis(40)
                {
                    tokio::time::sleep(Duration::from_millis(2)).await;
                    continue;
                }
                frame.fill(0.0);
                frame.len()
            };
            next_due += frame_duration;

            // 落后保护：积压超过 250ms 时丢弃积压重新对齐（避免处理陈旧音频 + AEC 失步）
            let lag = Instant::now().saturating_duration_since(next_due);
            if lag > Duration::from_millis(250) && self.state != State::Sleep {
                // 解码偶尔超时时保留麦克风积压及当前识别流，下几帧无等待地追赶。
                next_due = Instant::now() - frame_duration * 20;
            } else if lag > Duration::from_millis(250) {
                log_warn!(
                    "pipeline",
                    "音频积压 {:.0}ms，flush 采集并复位 AEC/VAD/ASR 重新对齐",
                    lag.as_secs_f64() * 1000.0
                );
                self.source.flush();
                self.aec.reset();
                self.vad.reset();
                self.asr.reset();
                self.render_roll.clear();
                self.render_energy.clear();
                self.roll.clear();
                self.gate.clear();
                self.aec_flush = 0;
                next_due = Instant::now();
            }

            // 消费 TTS worker 产出（非阻塞）
            self.drain_tts();
            self.start_next_synthesis();

            // 1) 喂 AEC 参考：当前播放中的 TTS 下一帧（render_queue）；无播放时旁路 AEC。
            // 设备 FIFO 会在同一帧内跨越句界。参考信号也拼满这一帧；
            // 每段分别补零会让长回复的参考逐步落后于麦克风中的外放回声。
            if !self.reply_paused && self.voice_hold == 0 {
                while self.render_queue.len() < self.cfg.frame_size && self.submitted_chunks > 0 {
                    let (pcm, text) = self.pending_tts.pop_front().expect("submitted PCM in queue");
                    self.submitted_chunks -= 1;
                    self.render_queue.extend(pcm);
                    if let Some(text) = text {
                        self.spoken_text.push_str(&text);
                        // 新句起播：AEC 未收敛，设置起步冷却避免回声误触发快路径
                        self.playback_cool_remaining = PLAYBACK_START_COOL_FRAMES;
                    }
                }
            }
            let mut render = vec![0.0f32; self.cfg.frame_size];
            let mut playing = false;
            if !self.reply_paused && self.voice_hold == 0 && self.render_queue.len() >= self.cfg.frame_size {
                let drained: Vec<f32> = self.render_queue.drain(..self.cfg.frame_size).collect();
                render.copy_from_slice(&drained);
                playing = true;
            } else if !self.reply_paused && self.voice_hold == 0 && !self.render_queue.is_empty() {
                let tail: Vec<f32> =
                    std::mem::take(&mut self.render_queue).into_iter().collect();
                render[..tail.len()].copy_from_slice(&tail);
                playing = true;
            }

            // 更新 render 历史（回声门用：长窗互相关对齐 + 每帧能量）
            let render_e: f32 = render.iter().map(|v| v * v).sum();
            self.render_roll.extend(render.iter().copied());
            self.render_energy.push_back(render_e);
            if self.render_energy.len() > ROLL_FRAMES + GATE_TAIL_MAX_MS / 10 {
                self.render_energy.pop_front();
                self.render_roll.drain(..self.cfg.frame_size);
            }

            // 播放刚结束时，继续用静音参考喂 AEC 冲刷尾部回声（0.5s），不立即旁路
            if playing {
                self.aec_flush = AEC_FLUSH_FRAMES;
            } else if self.aec_flush > 0 {
                self.aec_flush -= 1;
            }
            let use_aec = playing || self.aec_flush > 0;

            // 2) 采集：AEC 生效时消回声（参考 = render_queue 的 TTS PCM），否则透传 + 软件增益
            let (clean_raw, linear_raw) = if use_aec {
                self.aec.set_render(&render);
                self.aec.process_capture_dual(&frame[..n])
            } else {
                (frame[..n].to_vec(), frame[..n].to_vec())
            };
            // 统一在 AEC 之后乘增益，避免 VAD 阈值在启用/旁路间跳变
            let clean: Vec<f32> = clean_raw.iter().map(|v| v * self.cfg.pre_gain).collect();
            let linear: Vec<f32> = linear_raw.iter().map(|v| v * self.cfg.pre_gain).collect();

            // 更新打断前快照（最近 1.5s：原始麦克风 / AEC 输出 / render + 人声候选标志）
            // 与回声门的 200ms 历史。快照每帧都记：冷却期 / 被相关性门压住时说的话也要能回灌。
            self.gate.push_raw(&frame[..n]);
            self.gate.push_clean(&clean);
            self.roll.push_back(RollFrame {
                raw: frame[..n].into(),
                clean: clean.clone().into(),
                linear: linear.into(),
                render: render.clone().into(),
                candidate: false,
                clear_near_speech: false,
                raw_echo: 0.0,
                rms: rms_of(&clean),
                ncc: 0.0,
            });
            while self.roll.len() > ROLL_FRAMES {
                self.roll.pop_front();
            }

            // AEC 开关切换日志（回声消除启用/旁路）
            if use_aec != aec_active {
                aec_active = use_aec;
                if use_aec {
                    log_debug!("pipeline", "AEC 启用（播放中/冲刷尾帧，回声消除）");
                } else {
                    log_debug!("pipeline", "AEC 旁路（软件增益 x{:.2}）", self.cfg.pre_gain);
                }
            }

            // 采集音量（归一化 0..1，供语音球音频响应）。
            // 每 2 帧发一次（~20ms）：5 帧(~50ms) 跟随延迟明显，波纹滞后于语音。
            frame_count += 1;
            if self.echo_suppress_frames > 0 {
                self.echo_suppress_frames -= 1;
            }
            if frame_count % 2 == 0 {
                let rms = (clean.iter().map(|v| v * v).sum::<f32>() / clean.len() as f32).sqrt();
                let all = (rms * 6.0).clamp(0.0, 1.0);
                let (low, mid, high) = band_energies(&clean, self.cfg.sample_rate);
                self.emit(&events, PipelineEvent::AudioBands { low, mid, high, all });

                // TTS 播放频带（波纹响应 TTS 合成的音调/音量）
                let speak_rms =
                    (render.iter().map(|v| v * v).sum::<f32>() / render.len() as f32).sqrt();
                let speak_all = (speak_rms * 4.0).clamp(0.0, 1.0);
                let (slow, smid, shigh) = band_energies(&render, self.cfg.sample_rate);
                self.emit(&events, PipelineEvent::SpeakAudioBands { low: slow, mid: smid, high: shigh, all: speak_all });
            }
            // 每秒心跳：确认管线仍在跑、麦克风在喂数据、实时率
            if frame_count % 100 == 0 {
                let rms = (clean.iter().map(|v| v * v).sum::<f32>() / clean.len() as f32).sqrt();
                let elapsed = loop_start.elapsed().as_secs_f64();
                let rate = (frame_count as f64 * frame_duration.as_secs_f64()) / elapsed.max(1e-9);
                let backlog = Instant::now().saturating_duration_since(next_due);
                log_debug!(
                    "pipeline",
                    "心跳: 状态={:?}, 帧={}, 实时率={:.1}%, 积压={:.0}ms, 输入RMS={:.4}",
                    self.state,
                    frame_count,
                    rate * 100.0,
                    backlog.as_secs_f64() * 1000.0,
                    rms
                );
            }

            // 3) 状态机分发
            match self.state {
                State::Sleep => {
                    self.vad.accept(&clean);
                    if let Some(kw) = self.kws.detect(&clean) {
                        self.do_wake(&events, kw);
                    }
                }
                State::Awake => {
                    self.play_beep(); // 唤醒确认音，提示用户可说话
                    self.vad.reset(); // 清掉唤醒词残留语音
                    self.asr.reset(); // 丢弃 ASR 流里可能残留的唤醒词尾音
                    self.speech_started = false;
                    self.no_speech = 0;
                    self.silence = 0;
                    self.grace_remaining = self.cfg.grace_frames; // 跳过唤醒词尾部
                    self.set_state(&events, State::Listening);
                }
                State::Listening => {
                    // 打断音频转储：录制打断后的原始 / AEC 输出（未开启时零开销）
                    self.dump.push(&frame[..n], &clean);
                    // 宽限期：跳过唤醒词/TTS 尾部回声，避免误触发 VAD/ASR
                    if self.grace_remaining > 0 {
                        self.grace_remaining -= 1;
                        continue;
                    }
                    // 持续对话中重说唤醒词：重置本轮（避免被当成普通输入）
                    if let Some(kw) = self.kws.detect(&clean) {
                        if self.reply_paused {
                            self.discard_reply();
                        }
                        self.do_wake(&events, kw);
                        continue;
                    }
                    self.vad.accept(&clean);
                    let p: Partial = self.asr.stream(&clean);
                    if !p.text.is_empty() {
                        log_debug!("pipeline", "听: {}", p.text);
                        self.last_partial = p.text.clone();
                        self.emit(&events, PipelineEvent::AsrPartial(p.text));
                    }
                    if self.vad.is_speech() {
                        if !self.speech_started {
                            self.t_voice_onset = Some(Instant::now());
                            log_debug!("pipeline", "VAD 检出人声，开始转写");
                        }
                        self.speech_started = true;
                        self.no_speech = 0;
                        self.silence = 0;
                    } else if self.speech_started {
                        self.silence += 1;
                        // 使用完整静音窗口。partial 可能停在句中换气处，不能据此提前提交。
                        if self.silence >= self.cfg.silence_timeout_frames {
                            let mut text = self.asr.finish();
                            self.speech_started = false;
                            // 识别为空时，用最后一次非空 partial 兜底，避免整句丢失
                            if text.is_empty() && !self.last_partial.is_empty() {
                                log_warn!("pipeline", "finish 为空，用 partial 兜底: {}", self.last_partial);
                                text = std::mem::take(&mut self.last_partial);
                            }
                            if !text.is_empty() {
                                // 回声过滤：若识别文本与上轮回答高度相似，判定为回声并丢弃。
                                let echo_source = if self.reply_paused {
                                    Some(self.interrupted_text.as_str())
                                } else {
                                    self.last_assistant_text()
                                };
                                let is_echo = echo_source
                                    .map(|last| probable_reply_echo(&text, last, self.reply_paused || self.echo_suppress_frames > 0))
                                    .unwrap_or(false);
                                let vocalization = self.reply_paused &&
                                    text.trim().chars().all(|c| matches!(c, '啊' | '阿' | '呀' | '。' | '！' | '!'));
                                if is_echo || vocalization {
                                    log_info!("pipeline", "回声或单独试音，继续原回复: {text}");
                                    self.dump.finish(self.cfg.sample_rate, if vocalization { "vocalization" } else { "echo" }, &text);
                                    self.reset_turn_flags();
                                    self.vad.reset();
                                    self.asr.reset();
                                    self.silence = 0;
                                    self.last_partial.clear();
                                    self.grace_remaining = self.cfg.post_tts_grace_frames;
                                    if self.reply_paused {
                                        self.resume_reply(&events);
                                    }
                                } else if is_exit_command(&text) {
                                    if self.reply_paused {
                                        self.discard_reply();
                                    }
                                    log_info!("pipeline", "识别到退出口令: {text}，回 Sleep（待唤醒）");
                                    self.emit(&events, PipelineEvent::AsrFinal(text.clone()));
                                    self.dump.finish(self.cfg.sample_rate, "exit", &text);
                                    self.reset_turn_flags();
                                    self.vad.reset();
                                    self.asr.reset();
                                    self.last_partial.clear();
                                    self.speech_started = false;
                                    self.no_speech = 0;
                                    self.silence = 0;
                                    self.set_state(&events, State::Sleep);
                                } else {
                                    log_info!("pipeline", "识别完成: {text}");
                                    self.dump.finish(self.cfg.sample_rate, "final", &text);
                                    // 计时：唤醒 → 识别完成（ASR 阶段）
                                    self.t_asr_final = Some(Instant::now());
                                    if let Some(t0) = self.t_voice_onset {
                                        let ms = self
                                            .t_asr_final
                                            .unwrap()
                                            .duration_since(t0)
                                            .as_millis();
                                        log_info!("pipeline", "[TIMING] ASR识别 {ms}ms（本轮检出人声→识别完成）");
                                    }
                                    self.emit(&events, PipelineEvent::AsrFinal(text.clone()));
                                    if self.reply_paused {
                                        self.discard_reply();
                                    }
                                    self.history.push(Msg {
                                        role: "user".into(),
                                        content: text.clone(),
                                    });
                                    self.last_user_text = text;
                                    self.last_partial.clear();
                                    self.roll.clear();
                                    if let Some(fast_vad) = &mut self.fast_vad {
                                        fast_vad.reset();
                                    }
                                    self.set_state(&events, State::Thinking);
                                }
                            } else {
                                log_warn!("pipeline", "识别结果为空，留在 Listening（疑似漏句，可重说）");
                                self.dump.finish(self.cfg.sample_rate, "empty", "");
                                self.reset_turn_flags();
                                // 重置 VAD/ASR，让用户无需重新唤醒即可重说
                                self.vad.reset();
                                self.asr.reset();
                                self.last_partial.clear();
                                self.speech_started = false;
                                self.silence = 0;
                                self.no_speech = 0;
                                if self.reply_paused {
                                    self.resume_reply(&events);
                                }
                            }
                        }
                    } else {
                        // 唤醒后一直没开口：给足等待时间，超时才回睡眠
                        self.no_speech += 1;
                        if self.no_speech >= self.cfg.no_speech_timeout_frames {
                            log_warn!("pipeline", "长时间未开口，回 Sleep");
                            self.set_state(&events, State::Sleep);
                            self.no_speech = 0;
                        }
                    }
                }
                State::Thinking => {
                    // 思考期不做语音打断，但记录人声候选：用户边说边点击打断时，回灌才能从人声起点开始
                    self.frame_candidate(&clean, false, false);
                    // 启动 LLM 请求（异步拉 token，不阻塞音频循环）
                    if !self.llm_pending {
                        // 独立回复通道，旧请求的迟到 token 和 EOF 无法进入新轮。
                        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
                        self.llm_rx = rx;
                        self.t_llm_first_token = None;
                        self.t_tts_first_audio = None;
                        let cancel = CancellationToken::new();
                        self.llm_cancel = Some(cancel.clone());
                        let user = self.last_user_text.clone();
                        // 打断轮次且回灌了叠话段：把「被打断的句子 + 句首可能受损」告诉 LLM，
                        // 让它按最合理意图理解（「成功有什么好吃的」→ 成都），而不是纠正/调侃用户。
                        let prompt = self.build_user_prompt(&user);
                        self.reset_turn_flags();
                        // 历史末尾就是当前 user，这里再传 user 会重复；截掉末尾再传
                        let hist = &self.history[..self.history.len().saturating_sub(1)];
                        let stream = self.brain.respond(hist, &prompt, cancel);
                        tokio::spawn(async move {
                            let mut stream = stream;
                            loop {
                                let tok = tokio::select! {
                                    _ = tx.closed() => return,
                                    tok = stream.next() => tok,
                                };
                                let Some(tok) = tok else { break };
                                if tx.send(Some(tok)).is_err() {
                                    return;
                                }
                            }
                            let _ = tx.send(None); // 流结束
                        });
                        self.llm_pending = true;
                        self.llm_text.clear();
                        self.spoken_text.clear();
                        self.queued_texts.clear();
                        self.sentence_buf.clear();
                        self.speak_started = false;
                        self.playback_false_alarm = false;
                        self.submitted_chunks = 0;
                        self.pending_tts.clear();
                        self.next_pause_ms = 0;
                        self.tts_outstanding = 0;
                        self.tts_failed = false;
                        self.tts_in_sentence = false;
                    }
                    self.drain_llm(&events);
                }
                State::Speaking => {
                    self.drain_llm(&events);

                    let render_rms = rms_of(&render);
                    // 音节间隙当前帧可能静音，麦克风仍可收到延迟的外放。
                    let ref_valid = self.render_energy.iter().rev().take(1 + GATE_TAIL_MAX_MS / 10)
                        .any(|&e| e >= self.cfg.frame_size as f32 * 0.005_f32.powi(2));

                    // —— 本帧人声候选：快速 VAD（无则退回主 VAD）+ 能量门 + 回声门。每帧都算，不受冷却影响 ——
                    // 尾窗互相关每 2 帧搜一次（其余帧沿用上次结果）。
                    let candidate = captured && self.frame_candidate(&clean, ref_valid, frame_count % 2 == 0);

                    // 句首起播冷却：AEC 尚未收敛，回声会漏成「近端人声」，误触发快路径（fast_interrupt/暂缓播放）。
                    // 冷却内仍允许带确认帧数的慢路径打断，真人打断只是稍慢 ~150ms。
                    let cool = self.playback_cool_remaining > 0;
                    if cool {
                        self.playback_cool_remaining -= 1;
                    }

                    // 语音打断（barge-in）
                    if self.cfg.enable_barge_in {
                        let gate = self.last_gate;
                        // 残余回声明显时进一步延长确认，避免句中反复停播。
                        let uncertain = ref_valid
                            && !gate.energy_excess
                            && gate.erle_db < GATE_ERLE_UNCERTAIN_DB
                            && gate.ncc_raw_tail > GATE_UNCERTAIN_RAW_NCC;
                        let need = playback_confirmation(
                            self.cfg.min_speech_frames, ref_valid, uncertain, self.playback_false_alarm,
                        );
                        self.barge_in.set_min_speech_frames(need);
                        if frame_count % 50 == 0 {
                            log_debug!(
                                "pipeline",
                                "打断检测: rms={:.4} renderRMS={:.4} ncc_clean={:.3} ncc_tail={:.3} ncc_raw={:.3} 盈余={} 回声={} erle={:.0}dB 冷却={} 确认={}帧 候选={}",
                                rms_of(&clean),
                                render_rms,
                                gate.ncc_clean,
                                gate.ncc_tail,
                                gate.ncc_raw,
                                gate.energy_excess,
                                gate.echo_dominant,
                                gate.erle_db,
                                self.barge_in_cooldown,
                                need,
                                candidate
                            );
                        }
                        // 已确认的近端语音可跨过启动冷却。短暂弱音允许占两帧，
                        // 但最后一帧必须仍有人声；参考音不明确时使用原连续确认路径。
                        let fast_need = self.cfg.min_speech_frames.max(5)
                            + if self.playback_false_alarm { 4 } else { 0 };
                        let fast_interrupt = !cool && render_rms > 0.005 && self.fast_vad.is_some() && self.roll.back().is_some_and(|f| f.clear_near_speech)
                            && self.roll.iter().rev().take(fast_need + 2)
                                .filter(|f| f.clear_near_speech).count() >= fast_need;
                        let confirmed = if self.barge_in_cooldown > 0 {
                            self.barge_in_cooldown -= 1;
                            false
                        } else {
                            matches!(self.barge_in.on_frame(candidate), BargeInEvent::Interrupt)
                        };
                        if fast_interrupt || confirmed {
                            self.interrupt(&events, true);
                            continue;
                        }
                    }

                    // 仅近端人声暂缓播放。继续采集、做 VAD 和保留预录；真人接话仍可升级为打断。
                    // 句间停顿（顿号/逗号）处当前帧 render≈0，此时外放回声漏进麦克风会被误判成近端人声、
                    // 造成中途卡顿：只在 TTS 当前帧确实出声时才允许快路径/暂缓播放。
                    if self.cfg.enable_barge_in {
                        let early_voice = !cool && render_rms > 0.005 && self.fast_vad.is_some() && candidate &&
                            self.roll.iter().rev().take(4).filter(|f| f.clear_near_speech).count() >= 3;
                        if early_voice && (self.voice_hold > 0 || self.sink.is_playing()) {
                            if self.voice_hold == 0 {
                                log_debug!("pipeline", "暂缓播放: 近端人声");
                                self.pause_audio();
                            }
                            self.voice_hold = 20;
                        } else if self.voice_hold > 0 {
                            if candidate { self.voice_hold = self.voice_hold.max(6); }
                            self.voice_hold -= 1;
                            if self.voice_hold == 0 {
                                self.sink.resume();
                            }
                        }
                        if self.voice_hold > 0 {
                            continue;
                        }
                    }

                    // 已就绪的分块立即追加到设备 FIFO；AEC 参考和历史仍按播放边界推进。
                    for (pcm, _) in self.pending_tts.iter().skip(self.submitted_chunks) {
                        self.sink.write(pcm);
                    }
                    self.submitted_chunks = self.pending_tts.len();
                    if self.render_queue.is_empty() {
                        if let Some((pcm, text)) = self.pending_tts.pop_front() {
                            self.submitted_chunks -= 1;
                            self.render_queue = pcm.into();
                            if let Some(text) = text {
                                self.spoken_text.push_str(&text);
                                // 新句起播：AEC 未收敛，设置起步冷却避免回声误触发快路径
                                self.playback_cool_remaining = PLAYBACK_START_COOL_FRAMES;
                            }
                        }
                    }

                    // LLM 结束且全部播完 → 记历史，持续对话：回 Listening（而非 Sleep）
                    if !self.llm_pending
                        && self.tts_outstanding == 0
                        && self.waiting_synthesis.is_empty()
                        && self.pending_tts.is_empty()
                        && self.render_queue.is_empty()
                        && !self.sink.is_playing()
                    {
                        self.last_spoken.clone_from(&self.spoken_text);
                        let full = if self.tts_failed {
                            std::mem::take(&mut self.spoken_text)
                        } else {
                            std::mem::take(&mut self.llm_text)
                        };
                        if !full.trim().is_empty() {
                            self.history.push(Msg {
                                role: "assistant".into(),
                                content: full,
                            });
                        }
                        self.trim_history();
                        self.barge_in.reset();
                        self.reset_turn_flags();
                        // 计时：唤醒 → 说完（本轮总耗时）
                        if let Some(t0) = self.t_voice_onset {
                            let total_ms = Instant::now().duration_since(t0).as_millis();
                            log_info!("pipeline", "[TIMING] 本轮总耗时 {total_ms}ms（本轮检出人声→说完）");
                        }
                        if self.tts_failed {
                            log_warn!("pipeline", "回答中有句子合成失败，回到聆听");
                            self.emit(&events, PipelineEvent::SpeakFailed);
                        } else {
                            log_info!("pipeline", "回答结束（说完）");
                            self.emit(&events, PipelineEvent::SpeakEnd);
                        }
                        // 持续对话：回聆听等待下一句，超长静音才回睡眠
                        self.vad.reset();
                        self.asr.reset(); // 新一轮，丢弃上轮 TTS 尾部可能混入的回声
                        self.speech_started = false;
                        self.no_speech = 0;
                        self.silence = 0;
                        self.grace_remaining = 0; // AEC 仍在冲刷；首字立即进入 VAD/ASR。
                        self.echo_suppress_frames = 400; // 回答后 4s 内回声判定更严格
                        self.set_state(&events, State::Listening);
                    }
                }
            }

            // 实时节拍已在循环顶部处理（sleep 到下一帧），无需再手动让出
        }
    }

    /// 本帧打断人声候选：快速 VAD（未设置则退回主 VAD）+ 能量门 + 回声门。
    /// Speaking 与 Thinking 每帧调用；候选写入快照，供打断时「从人声起点」回灌。
    fn frame_candidate(&mut self, clean: &[f32], ref_valid: bool, tick: bool) -> bool {
        let vad_speech = match &mut self.fast_vad {
            Some(fv) => {
                fv.accept(clean);
                fv.is_speech()
            }
            None => {
                self.vad.accept(clean);
                self.vad.is_speech()
            }
        };
        let gate = self.gate.evaluate(
            &self.render_roll,
            &self.render_energy,
            ref_valid,
            vad_speech,
            tick,
        );
        self.last_gate = gate;
        let rms = rms_of(clean);
        let low_echo = !ref_valid || (gate.ncc_tail < 0.38 && gate.ncc_clean < 0.35
            && (gate.energy_excess || gate.ncc_raw_tail < GATE_UNCERTAIN_RAW_NCC));
        // 门限固定用 barge_in_min_rms，不因 low_echo（含 TTS 停顿 ref_valid=false）而 *0.65 降低：
        // 瞬时回声残留的低相关会被误判成 low_echo，降门限反而更容易误触发打断/暂缓（卡顿根因）。
        let floor = self.cfg.barge_in_min_rms;
        // 人声证据：不过提示音/冲击过滤，用于打断回灌的起点判定，避免句首被截断。
        let speech = vad_speech && rms >= floor && !gate.echo_dominant;
        // 触发打断的候选：额外过滤孤立冲击/高频窄带提示音，减少误打断。
        let candidate = speech && !impact_or_high_tone(clean, rms, self.cfg.sample_rate)
            && !self.roll.back().is_some_and(|f| broadband_burst(&f.raw));
        // 逐帧记下能量与回声判定：打断时按「能量起点」回灌，不依赖 VAD 何时才报人声
        // （快速 VAD 自身要 120ms 起步 + 模型窗口，候选起点比真实开口晚 200ms 左右，句首字落在回灌窗口之外）。
        if let Some(f) = self.roll.back_mut() {
            f.candidate = speech;
            f.clear_near_speech = candidate && low_echo;
            f.raw_echo = gate.ncc_raw_tail;
            f.rms = rms;
            f.ncc = if ref_valid { gate.ncc_tail } else { 0.0 };
        }
        candidate
    }

    /// 只有回灌触及上限才提示可能缺少句首。同时检测输入语言：英文为主时显式注入英文回答指令，
    /// 小模型对 system 里的通用语言规则遵循不稳，直接放到最新 user 消息最可靠。
    fn build_user_prompt(&self, user: &str) -> String {
        let mut prompt = user.to_string();
        if is_predominantly_english(user) {
            prompt.push_str("\n(Answer in English.)");
        }
        if self.head_truncated {
            prompt.push_str("\n（请直接回答能理解的问题。仅在缺少作答必需的信息时追问。）");
        }
        prompt
    }

    /// 把文本交给 TTS worker 异步合成（不阻塞音频循环）。
    fn queue_tts(&mut self, text: String) {
        let spoken = clean_tts_text(&text);
        if spoken.is_empty() {
            return;
        }
        self.waiting_synthesis.push_back((text, spoken));
        self.start_next_synthesis();
    }

    fn start_next_synthesis(&mut self) {
        if self.tts_outstanding != 0 || self.reply_paused || self.voice_hold != 0 { return; }
        let Some((text, spoken)) = self.waiting_synthesis.pop_front() else { return; };
        log_info!("pipeline", "TTS 合成请求: {spoken}");
        let epoch = self.tts_epoch.load(Ordering::Relaxed);
        if self.tts_tx.send((epoch, spoken)).is_ok() {
            self.tts_outstanding += 1;
            self.queued_texts.push_back(text);
        } else {
            self.tts_failed = true;
            log_warn!("pipeline", "TTS 合成线程已断开");
        }
    }

    /// 消费已完成重采样的 TTS 分块，按合成顺序入队。
    fn drain_tts(&mut self) {
        while let Ok((epoch, chunk, is_final)) = self.tts_pcm_rx.try_recv() {
            if epoch != self.tts_epoch.load(Ordering::Relaxed) {
                continue; // 陈旧结果（打断后遗留），丢弃
            }
            let is_first = !self.tts_in_sentence;
            if !chunk.is_empty() {
                let pcm16 = chunk;
                let dur = pcm16.len() as f32 / self.cfg.sample_rate as f32;
                // 计时：首个 LLM token → 首个 TTS 音频（TTS 合成延迟，取首块）
                if self.t_tts_first_audio.is_none() {
                    self.t_tts_first_audio = Some(Instant::now());
                    if let Some(t0) = self.t_llm_first_token {
                        let ms = self
                            .t_tts_first_audio
                            .unwrap()
                            .duration_since(t0)
                            .as_millis();
                        log_info!("pipeline", "[TIMING] TTS首音频 {ms}ms（首token→首块）");
                    }
                }
                // 首个分块：挂上本句文本（打断时写历史用）
                let text = if is_first {
                    self.queued_texts.pop_front()
                } else {
                    None
                };
                if let Some(sentence) = &text {
                    // 前一段已自然播空时，无须再补静音。静音也走相同的设备与 AEC 队列。
                    if self.next_pause_ms > 0 && (!self.pending_tts.is_empty() || self.sink.is_playing()) {
                        let samples = self.cfg.sample_rate as usize * self.next_pause_ms / 1000;
                        self.pending_tts.push_back((vec![0.0; samples], None));
                    }
                    // 按切句处的标点停顿（。150/，80/、45ms）；非标点不额外停顿。
                    self.next_pause_ms = sentence.trim_end().chars().next_back().map_or(0, pause_ms);
                }
                self.tts_in_sentence = true;
                log_debug!(
                    "pipeline",
                    "TTS 块入队: {dur:.2}s, {} 采样{}",
                    pcm16.len(),
                    if text.is_some() { "（句首）" } else { "" }
                );
                self.pending_tts.push_back((pcm16, text));
            }
            if is_final {
                // 若本句无任何分块（空音频），也要把句文本弹掉，避免 queued_texts 残留
                if !self.tts_in_sentence {
                    self.tts_failed = true;
                    self.queued_texts.pop_front();
                }
                self.tts_in_sentence = false;
                if self.tts_outstanding > 0 {
                    self.tts_outstanding -= 1;
                }
                log_info!("pipeline", "TTS 合成完成（流式，待播 {} 块）", self.pending_tts.len());
            }
        }
    }

    /// 消费 LLM token（非阻塞）：切句入队，处理流结束。
    fn drain_llm(&mut self, events: &UnboundedSender<PipelineEvent>) {
        loop {
            match self.llm_rx.try_recv() {
                Ok(Some(tok)) => {
                    // 计时：识别完成 → 首个 LLM token（首 token 延迟）
                    if self.t_llm_first_token.is_none() {
                        self.t_llm_first_token = Some(Instant::now());
                        if let Some(t0) = self.t_asr_final {
                            let ms = self
                                .t_llm_first_token
                                .unwrap()
                                .duration_since(t0)
                                .as_millis();
                            log_info!("pipeline", "[TIMING] LLM首token {ms}ms（识别完成→首token）");
                        }
                    }
                    self.llm_text.push_str(&tok);
                    self.sentence_buf.push_str(&tok);
                    while let Some(sentence) = Self::split_sentence(&mut self.sentence_buf) {
                        if !self.speak_started {
                            self.emit(events, PipelineEvent::SpeakStart(sentence.clone()));
                            self.speak_started = true;
                            self.barge_in_cooldown = self.cfg.barge_in_cooldown_frames;
                        }
                        self.queue_tts(sentence);
                        self.set_state(events, State::Speaking);
                    }
                }
                Ok(None) => {
                    self.llm_pending = false;
                    self.llm_cancel = None;
                    // 打印完整 LLM 回复，便于排查回答过长/复读/内容问题
                    log_info!("pipeline", "LLM 完整回复: {}", self.llm_text);
                    let rest = std::mem::take(&mut self.sentence_buf);
                    let rest = rest.trim().to_string();
                    if !rest.is_empty() {
                        if !self.speak_started {
                            self.emit(events, PipelineEvent::SpeakStart(rest.clone()));
                            self.speak_started = true;
                            self.barge_in_cooldown = self.cfg.barge_in_cooldown_frames;
                        }
                        self.queue_tts(rest);
                    }
                    // 只要还有音频待播放（合成中/排队中/播放中），就保持 Speaking，别误判成说完
                    let has_audio = self.tts_outstanding > 0
                        || !self.pending_tts.is_empty()
                        || !self.render_queue.is_empty();
                    if has_audio || self.speak_started {
                        self.set_state(events, State::Speaking);
                    } else {
                        log_warn!("pipeline", "LLM 空回复（无音频待播放），回 Sleep");
                        self.set_state(events, State::Sleep);
                    }
                }
                Err(_) => break,
            }
        }
    }

    /// 弱标点切分：所有句子统一在约 7 字符处的弱标点（、，,）切分，句末标点照常切。
    /// 短句让单句合成时间短于上一句播放时间，伪流式预取才能无缝衔接，消除句间静音。
    fn split_sentence(buf: &mut String) -> Option<String> {
        Self::split_impl(buf)
    }

    fn split_impl(buf: &mut String) -> Option<String> {
        const TARGET_CHARS: usize = 7;
        let mut previous = None;
        let mut chars = 0usize;
        for (offset, ch) in buf.char_indices() {
            chars += 1;
            let end = offset + ch.len_utf8();
            let next = buf[end..].chars().next();
            let sentence_end = matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n' | '；' | ';');
            // '.' 在数字/英文缩写里（3.14、e.g.）不算句末。
            let period_end = ch == '.'
                && !(previous.is_some_and(|c: char| c.is_ascii_alphanumeric())
                    && next.is_none_or(|c| c.is_ascii_alphanumeric()));
            if sentence_end || period_end {
                return Some(buf.drain(..end).collect());
            }
            // 累计 ≥7 字符后遇到顿号/逗号即切：所有句子统一短切，快速出音且无缝衔接。
            if chars >= TARGET_CHARS && matches!(ch, '、' | '，' | ',') {
                return Some(buf.drain(..end).collect());
            }
            previous = Some(ch);
        }
        None
    }

    /// 播放一个短促的唤醒确认音（880Hz，0.2s，衰减包络）。
    fn play_beep(&mut self) {
        let sr = self.cfg.sample_rate;
        let dur = 0.2f32;
        let freq = 880.0f32;
        let n = (sr as f32 * dur) as usize;
        let mut beep = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let env = (1.0 - t / dur) * 0.25;
            beep.push((2.0 * std::f32::consts::PI * freq * t).sin() * env);
        }
        self.sink.write(&beep);
    }
}

/// 短语和主题复述允许通过。只在播放重叠或尾音窗口内排除接近逐字重复的长片段。
fn probable_reply_echo(user: &str, reply: &str, recent_playback: bool) -> bool {
    recent_playback && is_echo_of(user, reply, echo_min_lcs(user, 0.90).max(6))
}

/// 判断 `user`（ASR 识别文本）是否是对上轮回答 `assistant` 的回声转写。
/// 只用最长公共子串判断（回声会保留连续字序；追问只是共享主题词、非连续子串）。
/// `min_lcs`：判定为回声所需的最长公共子串长度（回答后短时间内更严格；打断轮次按比例放宽）。
fn is_echo_of(user: &str, assistant: &str, min_lcs: usize) -> bool {
    let norm = |s: &str| -> String { s.chars().filter(|c| c.is_alphanumeric()).collect() };
    let u = norm(user);
    let a = norm(assistant);
    if u.chars().count() < 3 || a.chars().count() < 3 {
        return false;
    }
    longest_common_substring(&u, &a) >= min_lcs
}

/// 打断轮次的回声判定阈值：要求 `ratio`（如 0.8）以上的字符都是回声，且至少 5 字。
fn echo_min_lcs(text: &str, ratio: f32) -> usize {
    let n = text.chars().filter(|c| c.is_alphanumeric()).count();
    ((n as f32 * ratio).ceil() as usize).max(5)
}

/// 一帧的 RMS。
fn rms_of(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|v| v * v).sum::<f32>() / samples.len() as f32).sqrt()
}

/// 判断用户输入是否以英文为主（用于选择回复语言）。
/// 含 ≥2 个汉字判中文（中文夹英文术语仍走中文）；否则有英文字母判英文。
fn is_predominantly_english(text: &str) -> bool {
    let cjk = text.chars().filter(|&c| matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF)).count();
    let ascii = text.chars().filter(|c| c.is_ascii_alphabetic()).count();
    cjk < 2 && ascii > 0
}

/// 打断前每帧快照：原始麦克风、AEC 输出（含增益）、render 参考，以及人声证据。
struct RollFrame {
    raw: Box<[f32]>,
    clean: Box<[f32]>,
    /// AEC 线性回声消除输出（含 pre_gain，未过 NS/残余回声抑制）：保留近端低能量辅音。
    linear: Box<[f32]>,
    render: Box<[f32]>,
    /// 本帧是否人声候选（快速 VAD + 能量门 + 回声门都通过）。
    candidate: bool,
    clear_near_speech: bool,
    raw_echo: f32,
    /// AEC 输出本帧 RMS。
    rms: f32,
    /// 本帧 AEC 输出与 render 的尾窗互相关（无播放时为 0）：高 = 这帧能量是回声。
    ncc: f32,
}

/// 回灌时，一帧算「近端能量证据」的尾窗互相关上限：再高就当回声，不往前回灌。
const REWIND_NCC_MAX: f32 = 0.70;
/// 能量起点相对 VAD 候选起点最多往前多少帧（再往前即使有能量也不回灌，防把噪声接进句首）。
/// 70 帧 = 700ms：覆盖句首词与后续之间可能存在的 ~200ms 停顿，让句首词也能进回灌窗口。
const REWIND_ENERGY_LEAD_FRAMES: usize = 70;

/// 一帧的近端能量证据：AEC 输出能量明显高于底噪，且不像回声。
///
/// `floor` 是最近快照里 AEC 输出的最低 RMS（底噪），`min_rms` 是打断能量门限。
/// 快速 VAD 要连续 120ms 超阈才报人声，候选起点比真实开口晚 200ms 左右；
/// 打断回灌若只认候选，句首字就落在回灌窗口之外（实测「成都什么茶叶…」丢了「成都」）。
fn near_energy(f: &RollFrame, floor: f32, min_rms: f32) -> bool {
    let thr = (0.1 * min_rms).max(4.0 * floor);
    // 线性输出保留了被 AEC 后处理（NS）吃掉的低能量辅音（x/ch/h），用它也能判定开口，
    // 避免句首辅音落在回灌窗口之外（如「熊猫」的 x 被 clean 过消后 RMS 低于门限）。
    let linear_rms = rms_of(&f.linear);
    f.ncc < REWIND_NCC_MAX && (f.rms >= thr || linear_rms >= thr)
}

/// 按「VAD 候选 ∪ 能量证据」求回灌起点（下标）与是否触顶。
///
/// `roll` 为快照序列（末尾最近），`floor` 为底噪 RMS，`min_rms` 为打断能量门限。
/// 能量起点最多比 VAD 候选起点早 [`REWIND_ENERGY_LEAD_FRAMES`] 帧。
fn rewind_onset(roll: &VecDeque<RollFrame>, floor: f32, min_rms: f32) -> (Option<usize>, bool) {
    let cands: Vec<bool> = roll.iter().map(|f| f.candidate).collect();
    let vad_onset = speech_onset(&cands, 15, BARGE_IN_REWIND_FRAMES, 3).0;
    let flags: Vec<bool> = roll
        .iter()
        .map(|f| f.candidate || near_energy(f, floor, min_rms))
        .collect();
    let (onset, hit_cap) = speech_onset(&flags, 15, BARGE_IN_REWIND_FRAMES, 3);
    let onset = match (onset, vad_onset) {
        (Some(o), None) => Some(o),
        (None, _) => None,
        (Some(o), Some(v)) => {
            // 真正在说话的是候选那段：只从候选起点往前补能量证据，不跨到更早的无关声音。
            // 能量起点更早 → 起点被截住，句首可能仍不完整。
            let lim = v.saturating_sub(REWIND_ENERGY_LEAD_FRAMES);
            if o < lim {
                return (Some(lim), true);
            }
            Some(o.min(v))
        }
    };
    (onset, hit_cap)
}

/// 从人声候选序列（按时间顺序，末尾为最近一帧）回看当前这段连续人声的起点。
///
/// - `lookback`：最近多少帧内没有任何候选就视为「没在说话」；
/// - `cap`：最多回看多少帧（再往前即使还在说也不回灌，那部分必然是长时间叠话）；
/// - `max_gap`：允许的人声中断帧数（VAD 偶发掉一帧不应截断）。
///
/// 返回 `(起点下标, 是否触顶)`。
fn speech_onset(cands: &[bool], lookback: usize, cap: usize, max_gap: usize) -> (Option<usize>, bool) {
    let n = cands.len();
    let mut onset = None;
    let mut gap = 0usize;
    for i in (0..n).rev() {
        let back = n - i; // 已回看的帧数（i 为 n-1 时 back=1）
        if cands[i] {
            onset = Some(i);
            gap = 0;
        } else if onset.is_some() {
            gap += 1;
            if gap > max_gap {
                break;
            }
        } else if back >= lookback {
            break;
        }
        if onset.is_some() && back >= cap {
            return (onset, true);
        }
    }
    (onset, false)
}

/// 回声门输出（判定与诊断）。
#[derive(Clone, Copy, Debug, Default)]
struct GateOut {
    /// AEC 输出与 render（对齐延时，200ms 窗）的归一化互相关：高 = AEC 之后仍有回声。
    ncc_clean: f32,
    /// 原始麦克风与 render 的归一化互相关：高 = 麦克风里确实有 TTS 回声。
    ncc_raw: f32,
    /// AEC 输出最近 60ms 对 render 历史各延时的互相关最大值（每 2 帧更新一次，其余帧保持）。
    /// 不依赖延时估计，也不被长窗里的零值段稀释：残留回声成段漏出时可达 0.8–0.94。
    ncc_tail: f32,
    /// 原始麦克风最近 60ms 对 render 历史各延时的互相关最大值：高 = 麦克风此刻带着回声。
    /// 只在 AEC 衰减不足（erle < 10dB）时计算，其余为 0。
    ncc_raw_tail: f32,
    /// 近端能量盈余：麦克风能量显著高于「纯回声应有能量」。
    energy_excess: bool,
    /// 本帧判为回声占主导（否决打断）。
    echo_dominant: bool,
    /// AEC 对回声的衰减估计（dB，按原始 / AEC 输出能量比）。
    erle_db: f32,
}

/// 回声门判定阈值：AEC 输出与 render 的互相关超过它 → 判回声。
///
/// 回声与人声能量相当时互相关约 0.7，回声高 3dB 约 0.82，高 6dB 约 0.89。
/// 旧实现用 10ms 帧对 60 个 lag 取最大相关、阈值 0.55——语音自相关让最大值系统性
/// 偏高（日志常见 0.5–0.95），AEC 一旦未收敛就把真人语音判成回声。
const GATE_NCC_ECHO: f32 = 0.75;
/// 互相关高于此值：即使能量有盈余也判回声（AEC 后基本只剩回声）。
const GATE_NCC_HARD: f32 = 0.90;
/// 短窗尾窗互相关的回声阈值：AEC 输出最近 60ms 与 render 历史（任一延时）互相关超过它 → 判回声。
///
/// 实测（2026-11-28 打断录音）：麦克风驱动自带回声抑制，平时把回声压成数字零，遇到响亮音节
/// 又成段漏出 100–300ms 回声；此时 AEC 多半没收敛（erle 2–8dB），残留回声与 render 在 60ms
/// 尾窗上的互相关高达 0.8–0.94。200ms 长窗里混着前面的零值段，互相关被稀释到 0.6 以下，
/// 拦不住，于是漏出的回声被当成「用户开口」，把回答截断。
const GATE_TAIL_ECHO: f32 = 0.70;
/// 尾窗互相关高于此值：即使能量有盈余也判回声。
const GATE_TAIL_HARD: f32 = 0.85;
/// 尾窗长度：60ms（帧数）。
const GATE_TAIL_WIN_FRAMES: usize = 6;
/// 尾窗互相关的最大搜索延时：1200ms（真实设备回声实测 ~960ms，需覆盖）。
const GATE_TAIL_MAX_MS: usize = 1200;
/// AEC 对回声的衰减低于它（dB）视为「没收敛」：此时 AEC 输出里的能量分不清是人声还是回声。
const GATE_ERLE_UNCERTAIN_DB: f32 = 10.0;
/// 「没收敛」还要求麦克风此刻确实带着回声：原始麦克风尾窗与 render 的互相关超过它。
/// 否则扬声器音量很低时（麦克风几乎收不到回声，erle 天然很低）会被一直当成没收敛。
const GATE_UNCERTAIN_RAW_NCC: f32 = 0.40;
/// 回声门判定阈值：AEC 输出与 render 的互相关超过它 → 判回声。
/// 能量盈余倍数：麦克风短窗能量超过纯回声预测能量的 1.6 倍 → 有近端人声。
const GATE_ENERGY_EXCESS: f32 = 1.6;

/// 打断回声门。
///
/// 在「跟踪到的唯一延时」上做 200ms 长窗、采样级对齐的归一化互相关，取代
/// 「10ms 帧对 60 个 lag 取最大值」；并用能量盈余判定兜住 AEC 未收敛的情况：
/// 只要人声让麦克风能量明显高于纯回声应有的能量，就不受 AEC 收敛与否影响。
struct EchoGate {
    frame_size: usize,
    /// 窗口长度（采样）：200ms。
    win: usize,
    raw: VecDeque<f32>,
    clean: VecDeque<f32>,
    e_raw: f32,
    e_clean: f32,
    /// 跟踪的 render→capture 延时（采样）。
    delay_samples: f32,
    /// 回声路径增益（原始能量 / render 能量），仅在回声占主导且无人声时学习。
    echo_gain: Option<f32>,
    /// AEC 输出相对原始信号的增益平方（pre_gain²），用于 ERLE 估算。
    clean_gain_sq: f32,
    direct_path: Option<(usize, f32)>,
    /// 最近一次得到的 AEC 输出 / render 尾窗互相关最大值（每 2 帧更新，其余帧保持）。
    ncc_tail: f32,
    /// 最近一次得到的原始麦克风 / render 尾窗互相关最大值（仅 AEC 衰减不足时计算）。
    ncc_raw_tail: f32,
}

impl EchoGate {
    fn new(
        frame_size: usize,
        sample_rate: u32,
        win_frames: usize,
        initial_delay_ms: i32,
        clean_gain: f32,
    ) -> Self {
        let win = frame_size * win_frames;
        Self {
            frame_size,
            win,
            raw: VecDeque::with_capacity(win + frame_size),
            clean: VecDeque::with_capacity(win + frame_size),
            e_raw: 0.0,
            e_clean: 0.0,
            delay_samples: initial_delay_ms as f32 * sample_rate as f32 / 1000.0,
            echo_gain: None,
            clean_gain_sq: clean_gain * clean_gain,
            direct_path: None,
            ncc_tail: 0.0,
            ncc_raw_tail: 0.0,
        }
    }

    fn clear(&mut self) {
        self.raw.clear();
        self.clean.clear();
        self.e_raw = 0.0;
        self.e_clean = 0.0;
        self.echo_gain = None;
        self.direct_path = None;
        self.ncc_tail = 0.0;
        self.ncc_raw_tail = 0.0;
    }

    fn push_raw(&mut self, s: &[f32]) {
        push_hist(&mut self.raw, &mut self.e_raw, s, self.win);
    }

    fn push_clean(&mut self, s: &[f32]) {
        push_hist(&mut self.clean, &mut self.e_clean, s, self.win);
    }

    /// 本帧回声门判定。`ref_valid=false`（TTS 停顿 / 无播放）时没有回声，全部放行。
    /// `tick=true` 时做一次粗搜（调用方每两帧传一次，控制开销）。
    fn evaluate(
        &mut self,
        render: &VecDeque<f32>,
        render_e: &VecDeque<f32>,
        ref_valid: bool,
        vad_speech: bool,
        tick: bool,
    ) -> GateOut {
        let mut out = GateOut::default();
        if !ref_valid || self.frame_size == 0 || self.raw.len() < self.win || self.clean.len() < self.win {
            return out;
        }
        let fs = self.frame_size;
        let max_lag = render.len().saturating_sub(self.win);
        let d = (self.delay_samples.max(0.0).round() as usize).min(max_lag);
        out.ncc_clean = corr_hist(&self.clean, render, d);
        out.ncc_raw = corr_hist(&self.raw, render, d);
        // 尾窗互相关（60ms，任一延时，粗搜 2ms + 0.25ms 精搜）：每 2 帧更新一次，其余帧保持。
        // 长窗互相关会被前面的零值段稀释，拦不住成段漏出的回声；短窗只看最近 60ms。
        if tick {
            let fs = self.frame_size;
            let win = fs * GATE_TAIL_WIN_FRAMES;
            let max_lag = (fs * GATE_TAIL_MAX_MS / 10).min(render.len().saturating_sub(win));
            let (tail_ncc, _) = best_lag(&self.clean, render, win, max_lag);
            out.ncc_tail = tail_ncc;
            // 纯回声期（无人声）用原始麦克风对 render 的最佳 lag 校准延时估计，
            // 让长窗 ncc_clean/ncc_raw 在真实外放延时上对齐，而不是固定 initial_delay_ms。
            // 只在原始麦克风与 render 强相关（明显回声）时更新，避免人声自相关把延时拉偏。
            let (score, lag) = best_lag(&self.raw, render, win, max_lag);
            self.ncc_raw_tail = score;
            if !vad_speech && score > 0.9 {
                self.delay_samples = self.delay_samples * 0.8 + lag as f32 * 0.2;
            }
            if score > 0.99 {
                let offset = render.len() - lag - win;
                let reference = render.iter().skip(offset).take(win);
                let energy: f32 = reference.clone().map(|s| s * s).sum();
                if energy > 0.001 {
                    let dot: f32 = self.raw.iter().skip(self.raw.len() - win)
                        .zip(reference).map(|(a, b)| a * b).sum();
                    self.direct_path = Some((lag, dot / energy));
                }
            }
        } else {
            out.ncc_tail = self.ncc_tail;
        }
        self.ncc_tail = out.ncc_tail;

        let wf = self.win / fs; // 20 帧
        let sf = wf / 2; // 10 帧短窗
        let df = d / fs; // 延时折合帧数
        let re_n = render_e.len();
        let render_win = |frames: usize| -> Option<f32> {
            (re_n >= df + frames).then(|| {
                render_e.iter().skip(re_n - df - frames).take(frames).sum::<f32>()
            })
        };
        let e_render_long = render_win(wf);
        let e_render_short = render_win(sf);
        let e_raw_short: f32 = self
            .raw
            .iter()
            .rev()
            .take(sf * fs)
            .map(|v| v * v)
            .sum();

        // 学习回声路径增益：原始信号与 render 高度相关（回声占主导）且 VAD 未报人声
        if out.ncc_raw > 0.9 && !vad_speech {
            if let Some(er) = e_render_long {
                if er > 1e-6 {
                    let g = self.e_raw / er;
                    self.echo_gain = Some(match self.echo_gain {
                        Some(old) => old * 0.9 + g * 0.1,
                        None => g,
                    });
                }
            }
        }

        // 能量盈余（100ms 短窗）：人声让麦克风能量明显高于纯回声应有的能量
        let mut energy_excess = false;
        if let (Some(g), Some(er)) = (self.echo_gain, e_render_short) {
            if er > 1e-6 {
                energy_excess = e_raw_short > GATE_ENERGY_EXCESS * g * er;
            }
        }
        out.energy_excess = energy_excess;
        // 判定：
        // - 「强回声」（任一度量 > 硬阈值）：一律否决，AEC 之后基本只剩回声；
        // - 「像回声」（长窗互相关 > 0.75，或尾窗互相关 > 0.70）：除非麦克风能量有明显盈余，否则否决。
        let strong = out.ncc_clean > GATE_NCC_HARD || out.ncc_tail > GATE_TAIL_HARD;
        let echo_like = out.ncc_clean > GATE_NCC_ECHO || out.ncc_tail > GATE_TAIL_ECHO;
        out.echo_dominant = echo_like && (strong || !energy_excess);
        out.erle_db = if self.e_clean > 1e-9 {
            (10.0 * (self.e_raw * self.clean_gain_sq / self.e_clean).max(1e-4).log10())
                .clamp(-20.0, 80.0)
        } else {
            80.0
        };
        out.ncc_raw_tail = self.ncc_raw_tail;
        out.echo_dominant |= out.ncc_raw_tail > 0.92 && out.ncc_tail > GATE_UNCERTAIN_RAW_NCC && !energy_excess;
        out
    }
}

/// 追加到历史缓冲并维护滚动能量，保持长度不超过 `cap`。
fn push_hist(buf: &mut VecDeque<f32>, energy: &mut f32, s: &[f32], cap: usize) {
    for &v in s {
        *energy += v * v;
    }
    buf.extend(s.iter().copied());
    while buf.len() > cap {
        let v = buf.pop_front().unwrap_or(0.0);
        *energy -= v * v;
    }
}

/// 归一化互相关（绝对值，0..1）：`hist` 的末尾与 `render` 末尾回退 `lag` 个采样的位置对齐。
fn corr_hist(hist: &VecDeque<f32>, render: &VecDeque<f32>, lag: usize) -> f32 {
    let n = hist.len();
    if n == 0 || render.len() < n + lag {
        return 0.0;
    }
    corr_range(hist, 0, render, render.len() - n - lag, n)
}

/// `hist` 末尾 `win` 个采样 vs `render` 末尾回退 `lag` 后的 `win` 个采样。
fn corr_tail(hist: &VecDeque<f32>, win: usize, render: &VecDeque<f32>, lag: usize) -> f32 {
    let n = hist.len();
    if n < win || render.len() < win + lag {
        return 0.0;
    }
    corr_range(hist, n - win, render, render.len() - win - lag, win)
}

fn corr_range(
    hist: &VecDeque<f32>,
    h0: usize,
    render: &VecDeque<f32>,
    r0: usize,
    n: usize,
) -> f32 {
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
    for i in 0..n {
        let x = hist[h0 + i];
        let y = render[r0 + i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let den = (na * nb).sqrt();
    if den < 1e-9 {
        0.0
    } else {
        (dot / den).abs()
    }
}

/// `hist` 末尾 `win` 个采样对 `render` 历史各 lag 的互相关最大值及对应 lag。
///
/// 粗搜步长为 `win/30`（60ms 窗 → 2ms），再在峰值 `±步长` 内按 `步长/8` 精搜。
/// 粗搜步长若接近基音周期（4–5ms 以上），峰值会被量化削掉一半以上（实测 10ms 步长时
/// 0.9 的相关只剩 0.4）；2ms 步长落在语音自相关的主瓣内，峰值不会跑偏，精搜再补回量化损失。
fn best_lag(
    hist: &VecDeque<f32>,
    render: &VecDeque<f32>,
    win: usize,
    max_lag: usize,
) -> (f32, usize) {
    let step = (win / 30).max(1);
    let (mut m, mut best_lag) = (0f32, 0usize);
    let mut lag = 0usize;
    while lag <= max_lag {
        let c = corr_tail(hist, win, render, lag);
        if c > m {
            m = c;
            best_lag = lag;
        }
        lag += step;
    }
    let fine = (step / 8).max(1);
    let lo = best_lag.saturating_sub(step);
    let hi = (best_lag + step).min(max_lag);
    let mut lag = lo;
    while lag <= hi {
        if lag != best_lag {
            let c = corr_tail(hist, win, render, lag);
            if c > m {
                m = c;
                best_lag = lag;
            }
        }
        lag += fine;
    }
    (m, best_lag)
}

/// 打断音频转储（见 [`dump`] 模块文档）。
#[derive(Default)]
struct AudioDump {
    dir: Option<std::path::PathBuf>,
    seq: u64,
    post: Option<DumpPost>,
}

struct DumpPost {
    dir: std::path::PathBuf,
    sample_rate: u32,
    meta: String,
    raw: Vec<f32>,
    clean: Vec<f32>,
    frames: usize,
}

/// 打断后最多录制 15s（用户一直不说话则自动落盘）。
const DUMP_POST_MAX_FRAMES: usize = 1500;

impl AudioDump {
    /// 语音打断时调用：落盘打断前 1.5s 三路信号，开始录制打断后的音频。
    fn begin(&mut self, sample_rate: u32, roll: &VecDeque<RollFrame>, meta: String) {
        let Some(root) = self.dir.clone() else {
            return;
        };
        self.seq += 1;
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let dir = root.join(format!("{ts}_{}", self.seq));
        if std::fs::create_dir_all(&dir).is_err() {
            log_warn!("pipeline", "打断音频转储：创建目录失败 {}", dir.display());
            return;
        }
        let (mut raw, mut clean, mut linear, mut render) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for f in roll {
            raw.extend_from_slice(&f.raw);
            clean.extend_from_slice(&f.clean);
            linear.extend_from_slice(&f.linear);
            render.extend_from_slice(&f.render);
        }
        let _ = dump::write_wav(&dir.join("pre_raw.wav"), sample_rate, &raw);
        let _ = dump::write_wav(&dir.join("pre_clean.wav"), sample_rate, &clean);
        let _ = dump::write_wav(&dir.join("pre_linear.wav"), sample_rate, &linear);
        let _ = dump::write_wav(&dir.join("pre_render.wav"), sample_rate, &render);
        log_info!("pipeline", "打断音频转储 -> {}", dir.display());
        self.post = Some(DumpPost {
            dir,
            sample_rate,
            meta,
            raw: Vec::new(),
            clean: Vec::new(),
            frames: 0,
        });
    }

    fn push(&mut self, raw: &[f32], clean: &[f32]) {
        let full = match &mut self.post {
            Some(p) => {
                p.raw.extend_from_slice(raw);
                p.clean.extend_from_slice(clean);
                p.frames += 1;
                p.frames >= DUMP_POST_MAX_FRAMES
            }
            None => return,
        };
        if full {
            let sr = self.post.as_ref().map(|p| p.sample_rate).unwrap_or(16_000);
            self.finish(sr, "timeout", "");
        }
    }

    /// 端点时落盘打断后的音频与元信息。未在录制时为空操作。
    fn finish(&mut self, sample_rate: u32, label: &str, text: &str) {
        let Some(p) = self.post.take() else {
            return;
        };
        let _ = dump::write_wav(&p.dir.join("post_raw.wav"), sample_rate, &p.raw);
        let _ = dump::write_wav(&p.dir.join("post_clean.wav"), sample_rate, &p.clean);
        let meta = format!(
            "{}结局: {label}\n识别文本: {text}\n打断后帧数: {}\n",
            p.meta, p.frames
        );
        let _ = std::fs::write(p.dir.join("meta.txt"), meta);
    }
}

/// 高能量、频繁过零且短延时内缺少周期结构，是宽带突发噪声的证据。
fn broadband_burst(samples: &[f32]) -> bool {
    let energy: f32 = samples.iter().map(|v| v * v).sum();
    if samples.len() < 32 || energy < 0.07_f32.powi(2) * samples.len() as f32 {
        return false;
    }
    let crossings = samples.windows(2).filter(|p| p[0].is_sign_negative() != p[1].is_sign_negative()).count();
    crossings * 3 > samples.len() && (1..=12).all(|lag| {
        let dot: f32 = samples[lag..].iter().zip(samples).map(|(a, b)| a * b).sum();
        dot.abs() < 0.32 * energy
    })
}

/// 拦截孤立的高峰值脉冲和高频窄带提示音。高音人声含谐波，不能仅按音高拒绝。
fn impact_or_high_tone(samples: &[f32], rms: f32, sample_rate: u32) -> bool {
    if samples.len() < 4 || rms <= 0.0 {
        return false;
    }
    if samples.iter().any(|s| s.abs() > 7.0 * rms) {
        return true;
    }
    let crossings = samples.windows(2).filter(|p| p[0].is_sign_negative() != p[1].is_sign_negative()).count();
    if crossings * (sample_rate as usize) < 2 * 1400 * (samples.len() - 1) {
        return false;
    }
    // 单频信号满足 x[n-1] + x[n+1] = 2*cos(w)*x[n]。
    // 拟合残差很小时才视为提示音，避免拒绝宽带辅音。
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for p in samples.windows(3) {
        let x = p[1];
        let y = p[0] + p[2];
        xx += x * x;
        xy += x * y;
        yy += y * y;
    }
    xx > 0.0 && yy - xy * xy / xx < 0.015 * xx
}

/// 外放中短促的残余回声也会触发快速 VAD。保持整个候选段的基础确认时间，
/// 防止相关性在门限附近跳动时从 15 帧突然降为 6 帧。
fn playback_confirmation(base: usize, reference: bool, uncertain: bool, false_alarm: bool) -> usize {
    if !reference {
        return base;
    }
    let floor = if false_alarm {
        30 // 本轮已误暂停过：300ms
    } else if uncertain {
        22 // AEC 尚有明显残余回声：220ms
    } else {
        BARGE_IN_UNCERTAIN_FRAMES
    };
    base.max(floor)
}

/// 判断识别文本是否为退出口令（→ 回 Sleep 待唤醒）。
fn is_exit_command(text: &str) -> bool {
    let t = text
        .trim()
        .trim_matches(|c: char| matches!(c, '。' | '！' | '？' | '!' | '?' | '，' | '、' | ' '));
    matches!(t, "退出" | "退出吧" | "退下" | "再见" | "拜拜" | "再见吧" | "关闭" | "关闭吧" | "结束" | "结束吧" | "停止" | "睡觉" | "休息")
}

/// Goertzel 算法：估算单个频点的幅度（0..1 归一化）。
fn goertzel_mag(samples: &[f32], sample_rate: u32, freq: f32) -> f32 {
    let n = samples.len() as f32;
    if n < 4.0 {
        return 0.0;
    }
    let k = (0.5 + n * freq / sample_rate as f32).floor();
    let w = 2.0 * std::f32::consts::PI * k / n;
    let coeff = 2.0 * w.cos();
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    for &x in samples {
        let s0 = x + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let mag = (s1 * s1 + s2 * s2 - coeff * s1 * s2).sqrt() / (n / 2.0);
    (mag * 4.0).clamp(0.0, 1.0)
}

/// 频带能量：low/mid/high 三频带平均幅度（0..1），驱动语音球波纹随音调变化。
fn band_energies(samples: &[f32], sample_rate: u32) -> (f32, f32, f32) {
    let low =
        (goertzel_mag(samples, sample_rate, 150.0) + goertzel_mag(samples, sample_rate, 300.0)) / 2.0;
    let mid =
        (goertzel_mag(samples, sample_rate, 800.0) + goertzel_mag(samples, sample_rate, 1500.0)) / 2.0;
    let high =
        (goertzel_mag(samples, sample_rate, 3500.0) + goertzel_mag(samples, sample_rate, 5500.0)) / 2.0;
    (low, mid, high)
}

/// 最长公共子串长度（字符粒度，DP）。
fn longest_common_substring(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut dp = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    let mut max = 0;
    for i in 0..a.len() {
        for j in 0..b.len() {
            if a[i] == b[j] {
                dp[i + 1][j + 1] = dp[i][j] + 1;
                max = max.max(dp[i + 1][j + 1]);
            }
        }
    }
    max
}

fn pause_ms(ch: char) -> usize {
    match ch {
        '。' | '！' | '？' | '.' | '!' | '?' | '\n' => 150,
        '，' | ',' | '；' | ';' | '：' | ':' => 80,
        '、' => 45,
        _ => 0,
    }
}

/// 保留可朗读内容，数字的小数点和正负号转为读音。
fn clean_tts_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut previous = None;
    while let Some(ch) = chars.next() {
        let next_digit = chars.peek().is_some_and(char::is_ascii_digit);
        let prev_digit = previous.is_some_and(|c: char| c.is_ascii_digit());
        match ch {
            '.' if prev_digit && next_digit => out.push('点'),
            ',' if prev_digit && next_digit => {}
            '-' | '−' if next_digit => out.push(if prev_digit { '到' } else { '负' }),
            '+' if next_digit => out.push('正'),
            '%' | '％' if prev_digit => {
                let start = out.rfind(|c: char| !c.is_ascii_digit() && c != '点')
                    .map_or(0, |i| i + out[i..].chars().next().unwrap().len_utf8());
                out.insert_str(start, "百分之");
            }
            // 保留朗读停顿标点：句内顿号/逗号/分号/冒号 + 句末标点，TTS 才能自然断句（修复连读）
            '，' | '、' | '；' | '：' | '。' | '！' | '？' | ';' | ':' | '!' | '?' => out.push(ch),
            // 英文句号/逗号（非数字内）按中文停顿处理
            '.' => out.push('。'),
            ',' => out.push('，'),
            '\n' => out.push('。'),
            c if c.is_alphanumeric() => out.push(c),
            _ => out.push(' '),
        }
        previous = Some(ch);
    }
    let joined = out.split_whitespace().collect::<Vec<_>>().join(" ");
    // 纯标点/空白会被 Qwen3-TTS 当成空内容，生成拟声填充，必须丢弃
    if !joined.chars().any(|c| c.is_alphanumeric()) {
        return String::new();
    }
    joined
}

