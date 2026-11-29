//! 轻量文件日志：把语音球管线关键事件写入带时间戳的日志文件。
//!
//! 用于排查「说话没反馈」「唤醒不灵敏」「不出声」等整条链路问题。
//!
//! 用法：
//! ```ignore
//! logging::init_file("voice_orb.log");
//! logging::log_info!("pipeline", "状态 -> {:?}", state);
//! ```
//!
//! 日志格式：`本地时间 [+启动秒数] [级别] target: 内容`，同时回显到 stderr。

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

/// 日志级别（从低到高）。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Level {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
}

struct Logger {
    file: Option<File>,
    level: Level,
    start: Instant,
}

static LOGGER: Mutex<Option<Logger>> = Mutex::new(None);

/// 打开日志文件（追加写）。路径建议用项目根下的 `voice_orb.log`。
pub fn init_file(path: impl AsRef<Path>) {
    let path = path.as_ref();
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| eprintln!("[logging] 无法打开日志文件 {}: {e}", path.display()))
        .ok();
    let start = Instant::now();
    let mut logger = Logger {
        file,
        level: Level::Debug,
        start,
    };
    let banner = format!(
        "========== 语音球管线日志开始（本地时间 {}）==========",
        wall_clock()
    );
    if let Some(f) = logger.file.as_mut() {
        let _ = writeln!(f, "{banner}");
        let _ = f.flush();
    }
    eprintln!("{banner}");
    *LOGGER.lock().unwrap() = Some(logger);
}

/// 写一条日志（宏的入口）。
pub fn emit(level: Level, target: &str, msg: &str) {
    let mut guard = LOGGER.lock().unwrap();
    let logger = match guard.as_mut() {
        Some(l) => l,
        None => {
            // 未初始化时仍回显到 stderr，便于 CLI 下观察
            eprintln!("[未初始化] [{:<5}] {target}: {msg}", level_name(level));
            return;
        }
    };
    if level < logger.level {
        return;
    }
    let elapsed = logger.start.elapsed().as_secs_f64();
    let line = format!(
        "{} [+{:.3}s] [{:<5}] {target}: {msg}",
        wall_clock(),
        elapsed,
        level_name(level),
    );
    if let Some(f) = logger.file.as_mut() {
        let _ = writeln!(f, "{line}");
        let _ = f.flush();
    }
    // 同时回显到 stderr：CLI 下可实时观察；桌面 Tauri 无控制台也无妨（文件是主输出）
    eprintln!("{line}");
}

fn level_name(l: Level) -> &'static str {
    match l {
        Level::Debug => "DEBUG",
        Level::Info => "INFO",
        Level::Warn => "WARN",
        Level::Error => "ERROR",
    }
}

/// 本地时间 `YYYY-MM-DD HH:MM:SS.mmm`。
fn wall_clock() -> String {
    let Ok(now) = time::OffsetDateTime::now_local() else {
        return "????-??-?? ??:??:??.???".to_string();
    };
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        now.year(),
        u8::from(now.month()),
        now.day(),
        now.hour(),
        now.minute(),
        now.second(),
        now.millisecond(),
    )
}

#[macro_export]
macro_rules! log_debug {
    ($target:expr, $($arg:tt)*) => { $crate::emit($crate::Level::Debug, $target, &format!($($arg)*)) };
}

#[macro_export]
macro_rules! log_info {
    ($target:expr, $($arg:tt)*) => { $crate::emit($crate::Level::Info, $target, &format!($($arg)*)) };
}

#[macro_export]
macro_rules! log_warn {
    ($target:expr, $($arg:tt)*) => { $crate::emit($crate::Level::Warn, $target, &format!($($arg)*)) };
}

#[macro_export]
macro_rules! log_error {
    ($target:expr, $($arg:tt)*) => { $crate::emit($crate::Level::Error, $target, &format!($($arg)*)) };
}
