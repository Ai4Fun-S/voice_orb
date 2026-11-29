//! 语音球桌面应用（Tauri v2）：后台托盘 + orb 窗口 + 语音管线。

mod tray_icon;
mod voice;

use orb::OrbClick;
use agent::Brain;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{Emitter, Manager};

/// 一次文本请求的取消令牌与「语音已停」确认通道。
struct TextRequest {
    id: String,
    cancel: tokio_util::sync::CancellationToken,
    voice_ready: Option<tokio::sync::oneshot::Sender<Vec<agent::Msg>>>,
}

/// 文本会话：最近一次请求 ID + 当前进行中的请求。
#[derive(Default)]
struct TextSession {
    last_id: Option<String>,
    current: Option<TextRequest>,
}

/// 应用共享状态：控制通道（点击 → 管线）+ 文本聊天历史/文本会话。
struct AppState {
    control_tx: tokio::sync::mpsc::UnboundedSender<OrbClick>,
    text_session: std::sync::Mutex<TextSession>,
}

/// 优雅退出：通知管线清理子进程（llama-server 等），稍作等待后再退出进程。
fn graceful_exit(
    app: &tauri::AppHandle,
    control_tx: &tokio::sync::mpsc::UnboundedSender<OrbClick>,
) {
    let _ = control_tx.send(OrbClick::Shutdown);
    // 给管线线程足够时间处理 Shutdown 并回收 llama-server 子进程
    std::thread::sleep(std::time::Duration::from_secs(1));
    // 兜底：确保 llama-server 被回收，避免孤儿进程占用端口、导致下次启动报「端口 8080 不可用」
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("taskkill")
            .args(["/F", "/IM", "llama-server.exe"])
            .creation_flags(0x0800_0000) // CREATE_NO_WINDOW，避免闪黑框
            .output();
    }
    app.exit(0);
}

#[tauri::command]
fn wake(state: tauri::State<'_, AppState>) -> Result<(), String> {
    state.control_tx.send(OrbClick::Wake).map_err(|_| "语音管线未连接".to_string())
}

#[tauri::command]
fn interrupt(state: tauri::State<'_, AppState>) -> Result<(), String> {
    state.control_tx.send(OrbClick::Interrupt).map_err(|_| "语音管线未连接".to_string())
}

/// 取消唤醒：回到 Sleep（思考/说话中会先打断）。
#[tauri::command]
fn cancel_wake(state: tauri::State<'_, AppState>) -> Result<(), String> {
    state.control_tx.send(OrbClick::CancelWake).map_err(|_| "语音管线未连接".to_string())
}

/// 文本输入：先请求语音管线停止当前聆听/思考/播报，确认后走 LLM 流式文本回答，
/// 通过 `chat-token`/`chat-done` 事件把 token 与结束信号推给前端（带请求 ID）。
#[tauri::command]
async fn send_text(app: tauri::AppHandle, text: String, request_id: String) -> Result<(), String> {
    let text = text.trim().to_string();
    if text.is_empty() {
        return Ok(());
    }

    let (cancel, voice_ready) = {
        let state = app.state::<AppState>();
        let mut session = state.text_session.lock().unwrap();
        if let Some(previous) = session.current.take() {
            previous.cancel.cancel();
        }
        let cancel = tokio_util::sync::CancellationToken::new();
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        state
            .control_tx
            .send(OrbClick::PrepareText(request_id.clone()))
            .map_err(|_| "语音管线未就绪".to_string())?;
        session.last_id = Some(request_id.clone());
        session.current = Some(TextRequest {
            id: request_id.clone(),
            cancel: cancel.clone(),
            voice_ready: Some(ready_tx),
        });
        (cancel, ready_rx)
    };

    let history = tokio::select! {
        biased;
        _ = cancel.cancelled() => None,
        result = tokio::time::timeout(std::time::Duration::from_secs(5), voice_ready) => {
            result.ok().and_then(Result::ok)
        }
    };

    let mut full = String::new();
    let ready = history.is_some();
    if let Some(history) = history.filter(|_| !cancel.is_cancelled()) {
        let mut brain = agent::LlamaCppBrain::for_text("http://localhost:8080");
        let mut stream = brain.respond(&history, &text, cancel.clone());
        use futures_util::StreamExt;

        loop {
            let token = tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                token = stream.next() => token,
            };
            let Some(token) = token else { break };
            full.push_str(&token);
            let _ = app.emit(
                "chat-token",
                serde_json::json!({ "requestId": &request_id, "token": token }),
            );
        }
    }

    let cancelled = {
        let state = app.state::<AppState>();
        let mut session = state.text_session.lock().unwrap();
        let owns_request = session.current.as_ref().is_some_and(|request| request.id == request_id);
        let cancelled = cancel.is_cancelled() || !owns_request;
        if owns_request {
            if ready && !cancelled && !full.trim().is_empty() {
                let _ = state.control_tx.send(OrbClick::TextCompleted { user: text, assistant: full });
            }
            session.current.take();
        }
        cancelled
    };

    if !ready && !cancelled {
        return Err("语音管线未确认停止，请稍后重试".to_string());
    }
    let _ = app.emit(
        "chat-done",
        serde_json::json!({ "requestId": request_id, "cancelled": cancelled }),
    );
    Ok(())
}

#[tauri::command]
fn exit_app(app: tauri::AppHandle, state: tauri::State<'_, AppState>) {
    graceful_exit(&app, &state.control_tx);
}

/// 拖动语音球窗口（无边框窗口用原生拖动）。
#[tauri::command]
fn start_drag(window: tauri::WebviewWindow) {
    let _ = window.start_dragging();
}

/// 改变窗口高度，保持拖动后的左下角位置（左上角随高度变化，底部锚定）。
#[tauri::command]
fn resize_orb(window: tauri::WebviewWindow, height: u32) -> Result<(), String> {
    let target = height.clamp(46, 210);
    let inner = window.inner_size().map_err(|error| error.to_string())?;
    let outer = window.outer_size().map_err(|error| error.to_string())?;
    let position = window.outer_position().map_err(|error| error.to_string())?;
    let scale = window.scale_factor().map_err(|error| error.to_string())?;
    let logical = tauri::LogicalSize::new(294.0, f64::from(target));
    let inner_height = logical.to_physical::<u32>(scale).height;

    if inner.height == inner_height {
        return Ok(());
    }

    let outer_height = inner_height.saturating_add(outer.height.saturating_sub(inner.height));
    let mut top = position.y + outer.height as i32 - outer_height as i32;
    if let Some(monitor) = window.current_monitor().map_err(|error| error.to_string())? {
        let area = monitor.work_area();
        let maximum = (area.position.y + area.size.height as i32 - outer_height as i32)
            .max(area.position.y);
        top = top.clamp(area.position.y, maximum);
    }

    window
        .set_position(tauri::PhysicalPosition::new(position.x, top))
        .map_err(|error| error.to_string())?;
    window
        .set_size(tauri::PhysicalSize::new(inner.width, inner_height))
        .map_err(|error| error.to_string())
}

/// 输入法浮条式定位：与主屏工作区左边和底边等距。
/// 仅当目标位置与当前位置不同才设置，避免触发 Resized 循环。
fn reposition_orb(w: &tauri::WebviewWindow) {
    let size = w.outer_size().unwrap_or(tauri::PhysicalSize::new(294, 46));
    let (x, y) = match w.primary_monitor().ok().flatten() {
        Some(monitor) => {
            let area = monitor.work_area();
            let inset = (5.0 * monitor.scale_factor()).round() as i32;
            (
                area.position.x + inset,
                area.position.y + area.size.height as i32 - size.height as i32 - inset,
            )
        }
        None => return,
    };
    if let Ok(cur) = w.outer_position() {
        if cur.x == x && cur.y == y {
            return;
        }
    }
    let _ = w.set_position(tauri::PhysicalPosition::new(x, y));
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // 单实例锁：8787 端口抢占，失败说明已有实例在跑（审计 P0-5，防双开抢麦自激）
    let _instance_lock = match std::net::TcpListener::bind("127.0.0.1:8787") {
        Ok(listener) => listener,
        Err(_) => {
            eprintln!("语音球已在运行（端口 8787 被占用），本次退出");
            std::process::exit(0);
        }
    };

    let (control_tx, control_rx) = tokio::sync::mpsc::unbounded_channel::<OrbClick>();

    tauri::Builder::default()
        .manage(AppState {
            control_tx,
            text_session: std::sync::Mutex::new(TextSession::default()),
        })
        .invoke_handler(tauri::generate_handler![wake, interrupt, cancel_wake, send_text, exit_app, start_drag, resize_orb])
        .setup(move |app| {
            // 系统托盘
            let show = MenuItem::with_id(app, "show", "显示语音球", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "退出", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show, &quit])?;
            let _tray = TrayIconBuilder::with_id("orb-tray")
                .icon(tray_icon::orb_icon(pipeline::State::Sleep))
                .menu(&menu)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "quit" => {
                        let state = app.state::<AppState>();
                        graceful_exit(app, &state.control_tx);
                    }
                    "show" => {
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                    _ => {}
                })
                .build(app)?;

            // 去掉窗口背景（透明），消除 WebView2 默认白底；初始定位到托盘旁，之后可自由拖动
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.set_background_color(Some(tauri::window::Color(0, 0, 0, 0)));
                reposition_orb(&w);
            }

            // 启动语音管线：独立线程 + current_thread 运行时（aec3 非 Send，需单线程）
            let handle = app.handle().clone();
            std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("failed to build tokio runtime");
                rt.block_on(async move {
                    if let Err(e) = voice::run_pipeline(handle, control_rx).await {
                        logging::log_error!("desktop", "语音管线错误: {e}");
                    }
                });
            });

            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
