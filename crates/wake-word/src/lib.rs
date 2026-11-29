//! 唤醒词检测（zipformer KWS，sherpa-onnx）。

use sherpa_onnx::{KeywordSpotter, KeywordSpotterConfig, OnlineStream};

/// 唤醒词检测契约（trait）。
pub trait WakeWordDetector {
    /// 喂入 16kHz mono f32 采样，命中返回唤醒词。
    fn detect(&mut self, samples: &[f32]) -> Option<String>;
}

/// zipformer KWS 封装（流式，连续监听）。
pub struct ZipformerKws {
    kws: KeywordSpotter,
    stream: Option<OnlineStream>,
    samples_since_reset: usize,
    reset_interval: usize,
}

impl ZipformerKws {
    /// `model_dir`：KWS 模型目录（含 encoder/decoder/joiner/tokens）；`keywords_file`：唤醒词文件。
    pub fn new(model_dir: &str, keywords_file: &str) -> anyhow::Result<Self> {
        let encoder = format!("{model_dir}/encoder-epoch-99-avg-1-chunk-16-left-64.onnx");
        let decoder = format!("{model_dir}/decoder-epoch-99-avg-1-chunk-16-left-64.onnx");
        let joiner = format!("{model_dir}/joiner-epoch-99-avg-1-chunk-16-left-64.onnx");
        let tokens = format!("{model_dir}/tokens.txt");

        let mut config = KeywordSpotterConfig::default();
        config.model_config.transducer.encoder = Some(encoder);
        config.model_config.transducer.decoder = Some(decoder);
        config.model_config.transducer.joiner = Some(joiner);
        config.model_config.tokens = Some(tokens);
        config.model_config.provider = Some("cpu".to_string());
        config.model_config.num_threads = 1;
        config.model_config.debug = false;
        config.keywords_file = Some(keywords_file.to_string());
        // 降低阈值，提高真实麦克风音频下的唤醒命中率
        config.keywords_threshold = 0.05;

        let kws = KeywordSpotter::create(&config)
            .ok_or_else(|| anyhow::anyhow!("zipformer KWS 创建失败"))?;
        Ok(Self {
            kws,
            stream: None,
            samples_since_reset: 0,
            reset_interval: 480_000, // 30s，避免频繁重置把跨边界的唤醒词截断
        })
    }
}

impl WakeWordDetector for ZipformerKws {
    fn detect(&mut self, samples: &[f32]) -> Option<String> {
        let stream = self
            .stream
            .take()
            .unwrap_or_else(|| self.kws.create_stream());
        stream.accept_waveform(16_000, samples);
        self.samples_since_reset += samples.len();

        let mut hit = None;
        while self.kws.is_ready(&stream) {
            self.kws.decode(&stream);
            if let Some(r) = self.kws.get_result(&stream) {
                if !r.keyword.is_empty() {
                    hit = Some(r.keyword);
                    break;
                }
            }
        }

        if hit.is_some() || self.samples_since_reset >= self.reset_interval {
            self.kws.reset(&stream);
            self.samples_since_reset = 0;
            // stream 丢弃
        } else {
            self.stream = Some(stream);
        }
        hit
    }
}

