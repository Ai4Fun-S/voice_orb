//! 语音管线接入：在独立线程跑 pipeline，状态通过 Tauri 事件推给前端球。

use logging::log_info;
use orb::OrbClick;
use pipeline::{Pipeline, PipelineConfig, PipelineEvent, State};
use tauri::{Emitter, Manager};
use tokio::sync::mpsc::UnboundedReceiver;

/// 参考音色（models/qwen3-tts/female_best_1.wav）的转写文本。
/// Qwen3-TTS 的 in-context 声音克隆需要「参考音频 + 其转写」，转写让 backbone 以更丰富的
/// 上下文条件生成，音色更稳定一致（否则仅靠单个 speaker embedding 克隆，句间音色易漂移）。
const SPEAKER_REF_TEXT: &str = "二零二六年 one person company 火得不像话，二十多个城市出台专项扶持，三十八座城市建了一百四十三个 OPC 社区";

/// 语音球音频频带（0..1 归一化），序列化后通过 Tauri 事件推给前端。
#[derive(serde::Serialize, Clone)]
struct OrbAudioBands {
    low: f32,
    mid: f32,
    high: f32,
    all: f32,
}

fn state_str(s: State) -> &'static str {
    match s {
        State::Sleep => "sleep",
        State::Awake => "awake",
        State::Listening => "listening",
        State::Thinking => "thinking",
        State::Speaking => "speaking",
    }
}

/// 启动语音管线（阻塞运行，由调用方放进独立线程）。
pub async fn run_pipeline(
    app: tauri::AppHandle,
    control_rx: UnboundedReceiver<OrbClick>,
) -> anyhow::Result<()> {
    // 初始化文件日志：桌面应用无控制台，一切诊断都写入项目根 voice_orb.log
    let log_path = agent::model_path("voice_orb.log");
    logging::init_file(&log_path);
    log_info!("desktop", "语音球桌面管线启动，日志文件: {log_path}");

    // 模型路径
    let vad_model = agent::model_path("models/vad/silero_vad_v6.onnx");
    let kws_dir = agent::model_path("models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01");
    let asr_dir = agent::model_path("models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20");
    let keywords_file = format!("{kws_dir}/keywords.txt");
    // Qwen3-TTS 模型（backbone + mmproj 声码器 + 参考音色）
    let tts_backbone = agent::model_path("models/qwen3-tts/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf");
    let tts_mmproj = agent::model_path("models/qwen3-tts/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf");
    let tts_speaker_ref = agent::model_path("models/qwen3-tts/female_best_1.wav");
    log_info!(
        "desktop",
        "模型路径: vad={vad_model}, kws={kws_dir}, asr={asr_dir}, tts_backbone={tts_backbone}"
    );

    // 启动 llama-server（本地 LLM，替代 Ollama，Vulkan 加速）
    let llama_exe = agent::model_path("tools/llama-server/llama-server.exe");
    let llama_model = agent::model_path("models/llm/Qwen3.5-4B-Q4_K_M.gguf");
    let llama_child = agent::spawn_llama_server(&llama_exe, &llama_model, 8080).await?;
    log_info!("desktop", "llama-server 已启动（端口 8080，Vulkan）");
    // 后续装配/运行即使出错（`?` 提前返回），guard 的 Drop 也会杀掉子进程，不泄漏
    let _llama_guard = agent::ChildGuard::new(llama_child);

    // 启动第二个 llama-server 跑 Qwen3-TTS（端口 8081，backbone + mmproj 声码器）
    let tts_child = agent::spawn_tts_server(&llama_exe, &tts_backbone, &tts_mmproj, 8081).await?;
    log_info!("desktop", "llama-server(TTS) 已启动（端口 8081，Vulkan）");
    let _tts_guard = agent::ChildGuard::new(tts_child);

    // 预热：后台发一条空请求，编译 Vulkan 着色器 + 缓存 system prompt，消除首轮延迟；
    // 与后续 mic/speaker/vad/kws/asr/tts 模型加载并行，不阻塞启动。
    {
        let warmup_url = "http://localhost:8080".to_string();
        let warmup_system = agent::voice_prompt();
        tokio::spawn(async move {
            agent::warmup_llama_server(&warmup_url, &warmup_system).await;
        });
    }
    // 预热 TTS llama-server：后台发一条空请求，编译着色器 + 加载声码器，消除首轮 TTS 延迟。
    {
        let tts_warmup_url = "http://127.0.0.1:8081".to_string();
        tokio::spawn(async move {
            agent::warmup_tts_server(&tts_warmup_url).await;
        });
    }

    // 真实实现装配
    let mic = audio_core::MicCapture::new(16_000)?;
    let speaker = audio_core::Speaker::new(16_000)?;
    let aec = echo_cancel::Aec3EchoCanceller::new(&echo_cancel::AecConfig::default())?;
    let vad = vad::SileroVad::new(&vad_model, 16_000, 0.5, 0.25, 0.25)?;
    // 插话检测使用较短起音窗口；后续仍需通过持续人声、瞬态与回声判定。
    let fast_vad = vad::SileroVad::new(&vad_model, 16_000, 0.52, 0.08, 0.04)?;
    let kws = wake_word::ZipformerKws::new(&kws_dir, &keywords_file)?;
    let asr = asr::StreamingZipformer::new(&asr_dir)?;
    let brain = agent::LlamaCppBrain::new("http://localhost:8080", &agent::voice_prompt());
    let mut tts = tts::QwenTts::new("http://127.0.0.1:8081", Some(&tts_speaker_ref));
    // in-context 声音克隆：附上参考音色的转写，保证句间音色一致
    tts.set_speaker_ref_text(SPEAKER_REF_TEXT);
    log_info!("desktop", "全部引擎装配完成（mic/speaker/aec/vad/kws/asr/llm/qwen3-tts）");

    let mut p = Pipeline::new(
        mic,
        speaker,
        aec,
        vad,
        kws,
        asr,
        brain,
        tts,
        PipelineConfig::default(),
    );
    p.set_fast_vad(Some(Box::new(fast_vad)));
    // VOICE_ORB_DUMP=1：开启打断音频转储（logs/dumps/<时间戳>/），用于验证打断后的识别问题。
    // 默认关闭，零开销。
    let dump_on = std::env::var("VOICE_ORB_DUMP").map(|v| v == "1").unwrap_or(false);
    if dump_on {
        let dir = agent::model_path("logs/dumps");
        p.set_dump_dir(Some(std::path::PathBuf::from(dir.clone())));
        log_info!("desktop", "打断音频转储已开启 -> {dir}");
    }

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let run_fut = p.run_with_control(tx, control_rx);
    tokio::pin!(run_fut);

    log_info!("desktop", "语音球管线已启动（托盘点击/说唤醒词可用）");
    loop {
        tokio::select! {
            _ = &mut run_fut => break,
            ev = rx.recv() => {
                let Some(ev) = ev else { break };
                if matches!(ev, PipelineEvent::SpeakFailed) {
                    let _ = app.emit("orb-error", "部分语音合成失败，可以重新提问");
                }
                match &ev {
                    PipelineEvent::TextReady { request_id, history } => {
                        let state = app.state::<crate::AppState>();
                        let mut session = state.text_session.lock().unwrap();
                        if let Some(request) = session
                            .current
                            .as_mut()
                            .filter(|request| request.id == *request_id)
                        {
                            if let Some(ready) = request.voice_ready.take() {
                                let _ = ready.send(history.clone());
                            }
                        }
                    }
                    PipelineEvent::Wake { .. } => {
                        let state = app.state::<crate::AppState>();
                        let (text_request_id, text_was_pending) = {
                            let session = state.text_session.lock().unwrap();
                            // 尚未确认停止语音的文本请求排在这次唤醒之后。
                            let pending = session.current.as_ref().is_some_and(|request| {
                                if request.voice_ready.is_some() {
                                    true
                                } else {
                                    request.cancel.cancel();
                                    false
                                }
                            });
                            (session.last_id.clone(), pending)
                        };
                        let _ = app.emit(
                            "orb-activated",
                            serde_json::json!({
                                "textRequestId": text_request_id,
                                "textWasPending": text_was_pending,
                            }),
                        );
                    }
                    _ => {}
                }
                // 状态/音量推给前端球；其余事件已由 pipeline 内部写日志
                if let PipelineEvent::State(s) = &ev {
                    let _ = app.emit("orb-state", state_str(*s));
                    // 更新托盘图标（语音球注册到系统托盘，随状态变色常驻显示）
                    if let Some(tray) = app.tray_by_id("orb-tray") {
                        let _ = tray.set_icon(Some(crate::tray_icon::orb_icon(*s)));
                    }
                }
                if let PipelineEvent::AudioBands { low, mid, high, all } = &ev {
                    let _ = app.emit(
                        "orb-audio",
                        OrbAudioBands { low: *low, mid: *mid, high: *high, all: *all },
                    );
                }
                if let PipelineEvent::SpeakAudioBands { low, mid, high, all } = &ev {
                    let _ = app.emit(
                        "orb-audio-tts",
                        OrbAudioBands { low: *low, mid: *mid, high: *high, all: *all },
                    );
                }
            }
        }
    }
    Ok(())
}
