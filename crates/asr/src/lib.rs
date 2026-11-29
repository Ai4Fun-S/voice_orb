//! 流式语音识别（streaming zipformer 中英双语，sherpa-onnx）。

use sherpa_onnx::{OnlineRecognizer, OnlineRecognizerConfig, OnlineStream};

/// 若路径含非 ASCII（中文），复制到临时英文目录并返回英文路径；否则原样返回。
/// 用于绕过 sherpa-onnx C++ 侧 `fopen` 无法打开中文路径的限制（如 bpe.vocab）。
fn ensure_ascii_path(path: &str) -> String {
    if path.is_ascii() {
        return path.to_string();
    }
    let file_name = std::path::Path::new(path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let dest_dir = std::env::temp_dir().join("sherpa-ascii");
    let _ = std::fs::create_dir_all(&dest_dir);
    let dest = dest_dir.join(&file_name);
    if !dest.exists() {
        let _ = std::fs::copy(path, &dest);
    }
    dest.to_string_lossy().replace('\\', "/")
}

/// 部分/最终转写结果。
#[derive(Clone, Debug, Default)]
pub struct Partial {
    pub text: String,
}

/// 流式转写契约（trait）。
pub trait Transcriber {
    /// 喂入 16kHz mono f32 采样，返回当前部分结果。
    fn stream(&mut self, samples: &[f32]) -> Partial;
    /// 结束当前段，返回最终文本。
    fn finish(&mut self) -> String;
    /// 丢弃当前流里已积累的音频，开启新一轮。默认无操作。
    fn reset(&mut self) {}
    fn begin_interruption(&mut self) { self.reset(); }
}

fn is_cjk(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

/// 折叠流式识别输出里「连续重复的汉字」，消除逐字重复。
///
/// 只折叠 **5 连及以上**的病态重复（如「爱爱爱爱爱爱」→「爱」）；
/// 1–4 连全部原样保留（「谢谢」「哈哈哈」等合法叠字/笑声不受影响）。
/// 非汉字（英文/数字/标点）原样保留。
pub fn dedup_text(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if !is_cjk(c) {
            out.push(c);
            i += 1;
            continue;
        }
        let mut j = i;
        while j < chars.len() && chars[j] == c {
            j += 1;
        }
        let run = j - i;
        if run <= 4 {
            // 保留 1–4 连（2 连叠词、3/4 连笑声都合法）
            for _ in 0..run {
                out.push(c);
            }
        } else {
            // 只有 5 连及以上才是病态重复，折叠为 1
            out.push(c);
        }
        i = j;
    }
    out
}

/// 对打断后的整句和英文长句做本地复核。流式部分结果仍来自 Zipformer。
struct FinalPass {
    recognizer: sherpa_onnx::OfflineRecognizer,
    pcm: std::collections::VecDeque<f32>,
    too_long: bool,
    interrupted: bool,
}

impl FinalPass {
    fn load(models: &std::path::Path) -> Option<Self> {
        let dir = models.join("sherpa-onnx-sense-voice-2024-07-17");
        let model = dir.join("model.int8.onnx");
        let tokens = dir.join("sensevoice-tokens.txt");
        if !model.is_file() || !tokens.is_file() { return None; }
        let mut config = sherpa_onnx::OfflineRecognizerConfig::default();
        config.model_config.sense_voice.model = Some(model.to_string_lossy().into_owned());
        config.model_config.sense_voice.language = Some("auto".into());
        config.model_config.sense_voice.use_itn = false;
        config.model_config.tokens = Some(ensure_ascii_path(&tokens.to_string_lossy()));
        config.model_config.num_threads = 2;
        config.model_config.provider = Some("cpu".into());
        let recognizer = sherpa_onnx::OfflineRecognizer::create(&config)?;
        Some(Self { recognizer, pcm: std::collections::VecDeque::new(), too_long: false, interrupted: false })
    }

    fn accept(&mut self, samples: &[f32], decoding_words: bool) {
        if self.too_long {
            return;
        }
        self.pcm.extend(samples);
        if !decoding_words {
            // 保留起音前的音频。长时间待机和底噪不能耗尽整句复核的预算。
            let excess = self.pcm.len().saturating_sub(4 * 16_000);
            self.pcm.drain(..excess);
        } else if self.pcm.len() > 28 * 16_000 {
            self.too_long = true;
            self.pcm.clear();
        }
    }

    fn finish(&mut self, text: &mut String) {
        let english_words = text.split_whitespace()
            .filter(|w| w.chars().any(|c| c.is_ascii_alphabetic())).count();
        let chinese_chars = text.chars().filter(|&c| is_cjk(c)).count();
        // 叠话可能把英语首音识别成一个汉字。由整句模型再判断语言，保留真正的中英混说。
        let english_turn = english_words >= 3 && chinese_chars <= english_words;
        let chinese_turn = self.interrupted && chinese_chars >= 4;
        if !self.pcm.is_empty() && (english_turn || chinese_turn) {
            let stream = self.recognizer.create_stream();
            stream.accept_waveform(16000, self.pcm.make_contiguous());
            self.recognizer.decode(&stream);
            if let Some(result) = stream.get_result() {
                let final_chinese = result.text.chars().filter(|&c| is_cjk(c)).count();
                let same_language = if english_turn {
                    final_chinese == 0 && result.text.split_whitespace().count() >= 2
                } else {
                    final_chinese * 4 >= chinese_chars * 3
                };
                if same_language {
                    *text = result.text.trim().to_string();
                }
            }
        }
        self.reset();
    }

    fn reset(&mut self) {
        self.pcm.clear();
        self.too_long = false;
        self.interrupted = false;
    }
}

/// streaming zipformer 封装。
pub struct StreamingZipformer {
    recognizer: OnlineRecognizer,
    stream: OnlineStream,
    /// 最近一次非空的部分结果缓存，供 finish() 在 chunk 边界拿不到结果时兜底。
    last_text: String,
    final_pass: Option<FinalPass>,
}

impl StreamingZipformer {
    /// `model_dir`：ASR 模型目录（encoder/decoder/joiner/tokens/bpe.vocab）。
    pub fn new(model_dir: &str) -> anyhow::Result<Self> {
        // 归一化为绝对路径，避免 `..` 导致 C++ 侧打开 bpe.vocab 失败
        let model_dir = std::path::absolute(model_dir)
            .map_err(|e| anyhow::anyhow!("模型目录解析失败 {model_dir}: {e}"))?
            .to_string_lossy()
            .replace('\\', "/");

        let encoder = format!("{model_dir}/encoder-epoch-99-avg-1.onnx");
        let decoder = format!("{model_dir}/decoder-epoch-99-avg-1.onnx");
        let joiner = format!("{model_dir}/joiner-epoch-99-avg-1.onnx");
        let tokens = format!("{model_dir}/tokens.txt");
        // bpe.vocab 的 C++ 读取无法打开中文路径，若路径含非 ASCII 则复制到临时英文目录
        let bpe_vocab = ensure_ascii_path(&format!("{model_dir}/bpe.vocab"));

        let mut config = OnlineRecognizerConfig::default();
        config.model_config.transducer.encoder = Some(encoder);
        config.model_config.transducer.decoder = Some(decoder);
        config.model_config.transducer.joiner = Some(joiner);
        config.model_config.tokens = Some(tokens);
        config.model_config.bpe_vocab = Some(bpe_vocab);
        config.model_config.modeling_unit = Some("cjkchar+bpe".to_string());
        config.model_config.provider = Some("cpu".to_string());
        config.model_config.num_threads = 2;
        config.model_config.debug = false;
        // 端点交给 pipeline 的 VAD 判定，这里只负责持续解码
        config.enable_endpoint = false;
        // modified_beam_search 更稳，可减少流式重复字
        config.decoding_method = Some("modified_beam_search".to_string());
        // ★ 关键：modified_beam_search 必须配正的 max_active_paths。
        //   默认是 0（beam 为空），会导致每个 token 成对重复（如「小小爱爱同同同」）。
        config.max_active_paths = 4;

        let recognizer = OnlineRecognizer::create(&config)
            .ok_or_else(|| anyhow::anyhow!("streaming zipformer 创建失败"))?;
        let stream = recognizer.create_stream();
        Ok(Self {
            recognizer,
            stream,
            last_text: String::new(),
            final_pass: std::path::Path::new(&model_dir).parent().and_then(FinalPass::load),
        })
    }
}

impl Transcriber for StreamingZipformer {
    fn stream(&mut self, samples: &[f32]) -> Partial {
        self.stream.accept_waveform(16_000, samples);
        let mut text = String::new();
        while self.recognizer.is_ready(&self.stream) {
            self.recognizer.decode(&self.stream);
            if let Some(r) = self.recognizer.get_result(&self.stream) {
                if !r.text.is_empty() {
                    text = r.text;
                    self.last_text = text.clone(); // 缓存最新非空结果，供 finish() 兜底
                }
            }
        }
        if let Some(pass) = &mut self.final_pass { pass.accept(samples, !self.last_text.is_empty()); }
        Partial { text }
    }

    fn finish(&mut self) -> String {
        // 兜底：用 stream() 里缓存的上一次非空结果（finish 可能因帧数落在 chunk 边界拿不到新结果）
        let mut text = std::mem::take(&mut self.last_text);
        // Zipformer 的分块与右上下文都需要补齐；仅补 300ms 时词尾会留在未解码窗口。
        let tail = [0.0; 16_000];
        self.stream.accept_waveform(16_000, &tail);
        self.stream.input_finished();
        while self.recognizer.is_ready(&self.stream) {
            self.recognizer.decode(&self.stream);
        }
        // 关键：input_finished 后 is_ready 可能为 false，但 get_result 仍能取到最终文本，必须在循环外再取一次
        if let Some(r) = self.recognizer.get_result(&self.stream) {
            if !r.text.is_empty() {
                text = r.text;
            }
        }
        // 为下一轮准备新流
        self.stream = self.recognizer.create_stream();
        if let Some(pass) = &mut self.final_pass { pass.finish(&mut text); }
        dedup_text(&text)
    }

    fn begin_interruption(&mut self) {
        self.reset();
        if let Some(pass) = &mut self.final_pass { pass.interrupted = true; }
    }

    fn reset(&mut self) {
        self.stream = self.recognizer.create_stream();
        self.last_text.clear();
        if let Some(pass) = &mut self.final_pass { pass.reset(); }
    }
}

