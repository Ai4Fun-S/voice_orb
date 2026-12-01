//! 智能体 agent：本地 LLM 大脑（llama.cpp，流式 OpenAI 兼容 /v1/chat/completions）+ 子进程守护。
//! 未来扩展点都落在这个 crate：工具调用（tool use）、多轮规划（planning）、记忆（memory）、
//! 多模型路由（router）。当前只实现了最核心的 `Brain` trait + LlamaCppBrain。

use std::pin::Pin;

use futures_util::stream::{Stream, StreamExt};
use tokio_util::sync::CancellationToken;

use logging::{log_error, log_info};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

/// Windows 下隐藏子进程控制台窗口（llama-server 是控制台子系统程序，直接 spawn 会弹出黑窗）。
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// 桌面语音助手系统提示词（desktop 与 app 共用，避免两处同步）。
const FACTUAL_PROMPT: &str = "你是桌面助手「语音球」。回复语言与用户最新消息保持一致：中文问中文答、英文问英文答、其它语言用对应语言答。混合多语种时按用户意图选择主要语言（如中文夹英文术语用中文回答并保留术语原文；整句英文用英文回答）。沿用对话中已确认的条件、数字和术语；用户更正信息时以更正为准。区分事实、推测和建议，不编造数据、来源、经历或实时信息。不确定时说明具体哪里不确定；缺少会改变结论的信息时，问一个必要的澄清问题。历史中的打断标记仅供理解上下文，不朗读或续写被打断的回答。";

const BRIEF_ANSWER: &str = "口语化回复，整段回答不超过 60 个字，最多 2–3 句话。列清单时只给最推荐的 3–5 项。直接给出结论；缺少回答所需信息时才问一个必要的澄清问题，除此之外不反问、不追问。不复述问题，不用寒暄。使用纯文本格式，不要使用 markdown 格式，句子之间用顿号「、」、逗号「，」或句号「。」断开。";

pub fn voice_prompt() -> String {
    format!("{FACTUAL_PROMPT} 这是语音对话。{BRIEF_ANSWER}数值、单位和符号尽量用口语表达。使用适合朗读的纯文本。")
}

/// 解析项目根目录下路径为绝对路径。
/// 三级回退：`VOICE_ORB_HOME` 环境变量 → 可执行文件同级/资源目录/上一级（打包后）→
/// `CARGO_MANIFEST_DIR` 上溯两级（开发期）。
pub fn model_path(p: &str) -> String {
    let norm = |x: std::path::PathBuf| x.to_string_lossy().replace('\\', "/");
    if let Ok(home) = std::env::var("VOICE_ORB_HOME") {
        return norm(std::path::Path::new(&home).join(p));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            // Tauri 打包后的资源默认放在 exe 旁的 resources 目录。
            for base in [dir.to_path_buf(), dir.join("resources"), dir.join("..")] {
                let cand = base.join(p);
                if cand.exists() {
                    return std::path::absolute(&cand).map(norm).unwrap_or_else(|_| norm(cand));
                }
            }
        }
    }
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::path::absolute(base.join(p))
        .unwrap_or_else(|_| base.join(p))
        .to_string_lossy()
        .replace('\\', "/")
}

/// 退出时（无论成功/失败）杀掉 llama-server 子进程，避免 `?` 提前返回时泄漏。
pub struct ChildGuard(Option<std::process::Child>);
impl ChildGuard {
    pub fn new(child: std::process::Child) -> Self {
        Self(Some(child))
    }
}
impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// 一条对话消息。
#[derive(Clone, Debug)]
pub struct Msg {
    pub role: String,
    pub content: String,
}

/// 智能体契约（trait）。返回 token 流；取消时流会终止。
pub trait Brain: Send {
    fn respond(
        &mut self,
        history: &[Msg],
        user: &str,
        cancel: CancellationToken,
    ) -> TokenStream;
}

pub type TokenStream = Pin<Box<dyn Stream<Item = String> + Send>>;

fn check_server_port(port: u16) -> anyhow::Result<()> {
    std::net::TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| anyhow::anyhow!("本地推理服务端口 {port} 不可用: {e}"))?;
    Ok(())
}

/// 启动 llama-server（子进程），阻塞等待端口就绪后返回 Child。
/// 调用方负责在退出时 `child.kill()`。
pub async fn spawn_llama_server(
    exe: &str,
    model: &str,
    port: u16,
) -> anyhow::Result<std::process::Child> {
    check_server_port(port)?;
    let mut cmd = std::process::Command::new(exe);
    cmd.args([
        "-m",
        model,
        "--port",
        &port.to_string(),
        "-ngl",
        "99", // 全层数上 GPU（Vulkan 后端）
        "--ctx-size",
        "8192",
        "--host",
        "127.0.0.1",
        "--reasoning",
        "off", // 关闭 Qwen3.5 思考模式，直接输出回答，降低延迟
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW); // 隐藏 llama-server 控制台黑窗
    let child = cmd
        .spawn()
        .map_err(|e| anyhow::anyhow!("启动 llama-server 失败: {e}"))?;

    wait_for_server(child, port).await
}

/// 启动 llama-server 跑 Qwen3-TTS（加载 backbone + mmproj 声码器），阻塞等待端口就绪。
/// 与 LLM 的 llama-server 分开（llama-server 一次只能加载一个模型）。
pub async fn spawn_tts_server(
    exe: &str,
    backbone: &str,
    mmproj: &str,
    port: u16,
) -> anyhow::Result<std::process::Child> {
    check_server_port(port)?;
    let mut cmd = std::process::Command::new(exe);
    cmd.args([
        "-m",
        backbone,
        "-mm",
        mmproj,
        "--port",
        &port.to_string(),
        "-ngl",
        "99", // 全层数上 GPU（Vulkan），声码器也走 GPU 提速
        "-s",
        "42", // 固定随机种子，保证音色一致
        "--host",
        "127.0.0.1",
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW); // 隐藏 llama-server 控制台黑窗
    let child = cmd
        .spawn()
        .map_err(|e| anyhow::anyhow!("启动 llama-server(TTS) 失败: {e}"))?;

    wait_for_server(child, port).await
}

/// 启动阶段也持有 guard；健康检查失败、子进程退出或 future 被取消都会回收本次进程。
async fn wait_for_server(child: std::process::Child, port: u16) -> anyhow::Result<std::process::Child> {
    let mut guard = ChildGuard::new(child);
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(1))
        .build()?;
    let health = format!("http://127.0.0.1:{port}/health");
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        loop {
            let child = guard.0.as_mut().expect("guard owns child until ready");
            if let Some(status) = child.try_wait()? {
                anyhow::bail!("llama-server 提前退出（端口 {port}，{status}）");
            }
            if let Ok(resp) = client.get(&health).send().await {
                if resp.status().is_success() && child.try_wait()?.is_none() {
                    return Ok(guard.0.take().expect("ready child"));
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    }).await.map_err(|_| anyhow::anyhow!("llama-server 启动超时（端口 {port}）"))?
}

/// 预热 llama-server：发一条极短请求，触发首次推理（Vulkan 着色器编译）+ 缓存
/// system prompt 的 KV，消除首轮回答的冷启动延迟。可后台调用，与模型加载并行。
pub async fn warmup_llama_server(base_url: &str, system_prompt: &str) {
    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let body = serde_json::json!({
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "hi"}
        ],
        "stream": false,
        "max_tokens": 1,
    });
    let t0 = std::time::Instant::now();
    match client.post(&url).json(&body).send().await {
        Ok(resp) => {
            let status = resp.status();
            let _ = resp.text().await; // 读空 body，确保请求完整结束
            log_info!(
                "llm",
                "预热完成: HTTP {status}，耗时 {:.2}s",
                t0.elapsed().as_secs_f32()
            );
        }
        Err(e) => {
            log_error!("llm", "预热失败: {e}");
        }
    }
}

/// 预热 TTS llama-server：发一条极短请求，触发首次推理（Vulkan 着色器编译）+ 加载声码器，
/// 消除首轮 TTS 的冷启动延迟。可后台调用，与模型加载并行。
pub async fn warmup_tts_server(base_url: &str) {
    let client = reqwest::Client::new();
    let url = format!("{}/tts", base_url.trim_end_matches('/'));
    let body = serde_json::json!({ "input": "预热", "lang": "zh" });
    let t0 = std::time::Instant::now();
    // 重试直到 TTS 服务就绪（1.7B 模型 + 声码器加载中会返回 503）
    for _ in 0..120 {
        match client.post(&url).json(&body).send().await {
            Ok(resp) if resp.status().is_success() => {
                let _ = resp.bytes().await;
                log_info!(
                    "llm",
                    "TTS 预热完成: HTTP 200，耗时 {:.2}s",
                    t0.elapsed().as_secs_f32()
                );
                return;
            }
            Ok(resp) => {
                let _ = resp.bytes().await;
            }
            Err(e) => {
                log_error!("llm", "TTS 预热请求失败: {e}");
            }
        }
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
    }
    log_error!("llm", "TTS 预热超时（2 分钟未就绪）");
}

/// llama.cpp `llama-server` 流式客户端（OpenAI 兼容 API）。
pub struct LlamaCppBrain {
    client: reqwest::Client,
    base_url: String,
    system: String,
    max_tokens: u32,
}

impl LlamaCppBrain {
    pub fn new(base_url: &str, system_prompt: &str) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(3))
            .timeout(std::time::Duration::from_secs(90))
            .build()
            .unwrap_or_default();
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            system: system_prompt.to_string(),
            max_tokens: 128,
        }
    }
}

impl LlamaCppBrain {
    pub fn for_text(base_url: &str) -> Self {
        let prompt = format!("{FACTUAL_PROMPT} 这是文字对话。{BRIEF_ANSWER} 需要时用 Markdown 表示重点、列表或代码，简单回答直接写正文。");
        let mut brain = Self::new(base_url, &prompt);
        brain.max_tokens = 1024;
        brain
    }
}

impl Brain for LlamaCppBrain {
    fn respond(
        &mut self,
        history: &[Msg],
        user: &str,
        cancel: CancellationToken,
    ) -> TokenStream {
        log_info!("llm", "LLM 请求 -> {user}");
        let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);

        let mut messages: Vec<serde_json::Value> = Vec::new();
        messages.push(serde_json::json!({"role": "system", "content": self.system}));
        for m in history {
            messages.push(serde_json::json!({"role": m.role, "content": m.content}));
        }
        messages.push(serde_json::json!({"role": "user", "content": user}));

        let body = serde_json::json!({
            "messages": messages,
            "stream": true,
            "temperature": 0.6,
            "top_p": 0.9,
            "max_tokens": self.max_tokens,
            "repeat_penalty": 1.15,
        });

        let client = self.client.clone();
        let url = format!("{}/v1/chat/completions", self.base_url);
        tokio::spawn(async move {
            let request = || client.post(&url).json(&body).send();
            let mut result = tokio::select! {
                _ = cancel.cancelled() => return,
                result = request() => result,
            };
            // An idle local HTTP connection can close between voice turns.
            // Retry only before a response or any tokens have been delivered.
            if result.as_ref().is_err_and(|e| e.is_connect() || e.is_request()) {
                result = tokio::select! {
                    _ = cancel.cancelled() => return,
                    result = request() => result,
                };
            }
            let resp = match result {
                Ok(r) => r,
                Err(e) => {
                    log_error!("llm", "无法连接 llama.cpp({url}): {e}");
                    let _ = tx.send(format!("[错误] 无法连接 llama.cpp: {e}")).await;
                    return;
                }
            };
            if !resp.status().is_success() {
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                log_error!("llm", "llama.cpp HTTP {status}: {text}");
                let _ = tx.send(format!("[错误] llama.cpp HTTP {status}: {text}")).await;
                return;
            }

            let mut stream = resp.bytes_stream();
            let mut buf: Vec<u8> = Vec::new();
            loop {
                let chunk = tokio::select! {
                    _ = cancel.cancelled() => return,
                    chunk = stream.next() => chunk,
                };
                let Some(chunk) = chunk else { break };
                let chunk = match chunk {
                    Ok(c) => c,
                    Err(e) => {
                        log_error!("llm", "回复流中断: {e}");
                        break;
                    }
                };
                buf.extend_from_slice(&chunk);
                while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&line);
                    let line = line.trim();
                    if line == "data: [DONE]" {
                        return;
                    }
                    let line = line.strip_prefix("data: ").unwrap_or(line);
                    let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
                        continue;
                    };
                    // OpenAI SSE 格式：choices[0].delta.content
                    if let Some(content) = v["choices"][0]["delta"]["content"].as_str() {
                        if !content.is_empty() && tx.send(content.to_string()).await.is_err() {
                            return; // 接收端已关闭
                        }
                    }
                }
            }
        });

        let stream = futures_util::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|t| (t, rx))
        });
        Box::pin(stream)
    }
}

