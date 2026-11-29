import MarkdownIt from "markdown-it";
import { createOrbRenderer } from "./orb-renderer";
import {
  createPresetOrbStateConfiguration,
  resolveOrbStateParams,
  type OrbStateName,
  type OrbRenderTarget,
} from "./orb-states";
import type { StyleName } from "./presets";
import "./style.css";

const style: StyleName = "siri";
const config = createPresetOrbStateConfiguration(style);

let state: OrbStateName = "idle";
// 后端原始状态（sleep/awake/listening/thinking/speaking），用于点击唤醒/取消判断
let backendState = "sleep";
let microphoneAt = -Infinity;
let playbackAt = -Infinity;
let wakeStartedAt = -Infinity;
// 音频频带（0..1 归一化）：麦克风 + TTS 播放
type Bands = { low: number; mid: number; high: number; all: number };
const silence: Bands = { low: 0, mid: 0, high: 0, all: 0 };
const audioBands: Bands = { low: 0, mid: 0, high: 0, all: 0 };
const speakBands: Bands = { low: 0, mid: 0, high: 0, all: 0 };

function target(): OrbRenderTarget {
  return {
    state,
    params: { ...resolveOrbStateParams(config, state), contourDeform: 0, edgeGlow: 0 },
    activationDuration: config.activationDuration,
    transitionDuration: config.transitionDuration,
  };
}

const canvas = document.getElementById("orb") as HTMLCanvasElement;
const orbShell = document.getElementById("orb-shell") as HTMLButtonElement;
const disposeOrb = createOrbRenderer({
  canvas,
  getTarget: target,
  // 音频响应：仅在聆听时取麦克风频带，在播报时取 TTS 频带，其余静音。
  getAudioBands: () => {
    const now = performance.now();
    if (backendState === "listening" && now - microphoneAt < 250) return audioBands;
    if (backendState === "speaking" && now - playbackAt < 250) return speakBands;
    return silence;
  },
  getWakePulse: () => {
    const elapsed = (performance.now() - wakeStartedAt) / 480;
    return elapsed >= 0 && elapsed < 1 ? Math.sin(Math.PI * elapsed) : 0;
  },
  onError: (e) => {
    orbShell.classList.remove("is-rendering");
    console.error("orb:", e);
  },
  onReady: () => {
    orbShell.classList.add("is-rendering");
    console.log("orb ready");
  },
});

// 状态直通：管线发 sleep/awake/listening/thinking/speaking。
// 待唤醒(sleep)=idle 暗色；唤醒后(listening/thinking/speaking)=亮色。
function setState(s: string) {
  const next: OrbStateName =
    s === "sleep" ? "idle"
    : s === "listening" ? "listening"
    : s === "speaking" ? "speaking"
    : "thinking";
  if (next !== state) state = next;
}

// 频带平滑（EMA）
function setBands(target: Bands, b: Partial<Bands>) {
  for (const k of ["low", "mid", "high", "all"] as const) {
    const value = Number(b[k]);
    const v = Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
    target[k] = target[k] * 0.7 + v * 0.3;
  }
}

type TauriBridge = {
  core: { invoke<T>(command: string, args?: Record<string, unknown>): Promise<T> };
  event: { listen<T>(event: string, handler: (event: { payload: T }) => void): Promise<() => void> };
};

declare global {
  interface Window {
    __TAURI__?: TauriBridge;
  }
}

const tauri = window.__TAURI__;
const form = document.querySelector<HTMLFormElement>("#composer")!;
const input = document.querySelector<HTMLInputElement>("#message")!;
const toggle = document.querySelector<HTMLButtonElement>("#toggle-reply")!;
const shell = document.querySelector<HTMLElement>("#voice-stack")!;
const reply = document.querySelector<HTMLElement>("#reply")!;
const question = document.querySelector<HTMLElement>("#reply-question")!;
const body = document.querySelector<HTMLElement>("#reply-body")!;
const output = document.querySelector<HTMLElement>("#reply-text")!;
const markdown = new MarkdownIt({ html: false, breaks: true });
// 回答框用于阅读；链接保留地址供复制，图片仅显示说明，避免触发外部加载。
markdown.renderer.rules.link_open = () => "";
markdown.renderer.rules.link_close = (tokens, index) => {
  let open = index - 1;
  while (open >= 0 && tokens[open].type !== "link_open") open--;
  const href = tokens[open]?.attrGet("href");
  return href ? "（" + markdown.utils.escapeHtml(String(href)) + "）" : "";
};
markdown.renderer.rules.image = (tokens, index) => markdown.utils.escapeHtml(tokens[index].content);
const status = document.querySelector<HTMLElement>("#status")!;
const closeReply = document.querySelector<HTMLButtonElement>("#close-reply")!;

function invokeVoice(command: string) {
  void tauri?.core.invoke(command).catch((error: unknown) => console.error(command, error));
}

let requestedHeight = 46;
let appliedHeight = 46;
let resizing = false;

async function resizeWindow() {
  if (!tauri || resizing) return;
  resizing = true;
  try {
    while (appliedHeight !== requestedHeight) {
      const height = requestedHeight;
      await tauri.core.invoke("resize_orb", { height });
      appliedHeight = height;
    }
  } catch (error) {
    console.error("resize_orb", error);
    status.textContent = "无法调整回复窗口大小";
  } finally {
    resizing = false;
  }
}

new ResizeObserver(() => {
  requestedHeight = Math.ceil(shell.getBoundingClientRect().height) + 4;
  void resizeWindow();
}).observe(shell);

type ChatRun = {
  id: string;
  error?: string;
  pending: string;
  revealed: string;
  done: boolean;
  cancelled: boolean;
  returned: boolean;
  timer?: number;
  fallback?: number;
};

let active: ChatRun | undefined;
let displayed: ChatRun | undefined;
let hasAnswer = false;
let listenersReady = false;
let composing = false;

function updateToggle() {
  toggle.hidden = !hasAnswer || !reply.hidden;
  toggle.setAttribute("aria-expanded", String(!reply.hidden));
  toggle.title = reply.hidden ? "展开文字回答" : "收起文字回答";
  toggle.setAttribute("aria-label", toggle.title);
}

function appendText(run: ChatRun, text: string) {
  const follow = !reply.hidden && body.scrollHeight - body.clientHeight - body.scrollTop <= 4;
  run.revealed += text;
  output.innerHTML = markdown.render(run.revealed);
  if (follow) body.scrollTop = body.scrollHeight;
}

function reveal(run: ChatRun) {
  if (displayed !== run || run.timer !== undefined) return;
  if (run.pending) {
    if (reply.hidden) return;
    // 中文约每秒 11 字，拉丁字母连续显示得稍快，句读留出额外停顿。
    const char = String.fromCodePoint(run.pending.codePointAt(0)!);
    appendText(run, char);
    run.pending = run.pending.slice(char.length);
    const delay = /[。！？.!?\n]/u.test(char) ? 215 : /[，；、,;]/u.test(char) ? 140
      : /[a-zA-Z0-9\s]/u.test(char) ? 35 : 90;
    run.timer = window.setTimeout(() => {
      run.timer = undefined;
      reveal(run);
    }, delay);
    return;
  }
  if (active === run) return;
  body.setAttribute("aria-busy", "false");
  if (!hasAnswer) output.textContent = run.error ?? (run.cancelled ? "回复已取消。" : "未收到回复。");
  if (!reply.hidden) status.textContent = run.error ?? (run.cancelled ? "回复已取消" : "回复已结束");
}

function finish(run: ChatRun, error?: string) {
  if (active !== run) return;
  window.clearTimeout(run.fallback);
  active = undefined;
  run.error = error;
  reveal(run);
}

function addToken(token: string) {
  const run = active;
  if (!run || !token) return;
  run.pending += token;
  if (!hasAnswer && token.trim()) {
    hasAnswer = true;
    updateToggle();
  }
  reveal(run);
}

async function submitQuestion(text: string) {
  if (!tauri || !listenersReady || active) return;
  const id = crypto.getRandomValues(new Uint32Array(4)).join("-");
  const run: ChatRun = { id, pending: "", revealed: "", done: false, cancelled: false, returned: false };
  active = run;
  window.clearTimeout(displayed?.timer);
  displayed = run;
  hasAnswer = false;
  question.textContent = text;
  question.title = text;
  output.textContent = "";
  reply.hidden = false;
  body.scrollTop = 0;
  body.setAttribute("aria-busy", "true");
  status.textContent = "正在生成回复";
  input.value = "";
  input.focus();
  updateToggle();

  try {
    await tauri.core.invoke("send_text", { text, requestId: run.id });
    if (active !== run) return;
    run.returned = true;
    if (run.done) finish(run);
    else run.fallback = window.setTimeout(() => finish(run), 500);
  } catch (error) {
    console.error("send_text", error);
    if (active === run && !input.value) input.value = text;
    finish(run, "发送失败，请重试。");
  }
}

function hideReply() {
  reply.hidden = true;
  if (displayed) {
    window.clearTimeout(displayed.timer);
    displayed.timer = undefined;
    reveal(displayed);
  }
  updateToggle();
}

async function connect() {
  if (!tauri) return;
  try {
    await Promise.all([
      tauri.event.listen<string>("orb-state", ({ payload }) => {
        if (payload === "awake" && backendState !== payload) wakeStartedAt = performance.now();
        backendState = payload;
        setState(payload);
        orbShell.setAttribute("aria-pressed", String(payload !== "sleep"));
      }),
      tauri.event.listen<Partial<Bands>>("orb-audio", ({ payload }) => {
        microphoneAt = performance.now();
        setBands(audioBands, payload);
      }),
      tauri.event.listen<Partial<Bands>>("orb-audio-tts", ({ payload }) => {
        playbackAt = performance.now();
        setBands(speakBands, payload);
      }),
      tauri.event.listen<string>("orb-error", ({ payload }) => {
        reportError(payload);
      }),
    ]);
  } catch (error) {
    console.error("orb events", error);
  }

  try {
    await tauri.event.listen<{ textRequestId: string | null; textWasPending: boolean }>(
      "orb-activated",
      ({ payload }) => {
        const run = active;
        const requestId = run?.id ?? displayed?.id;
        if (requestId && (requestId !== payload.textRequestId || payload.textWasPending)) return;
        hideReply();
        if (run) {
          run.cancelled = true;
          finish(run);
        }
        input.blur();
        status.textContent = "已切换到语音交互";
      },
    );
    await tauri.event.listen<{ requestId: string; token: string }>("chat-token", ({ payload }) => {
      if (active?.id === payload.requestId) addToken(payload.token);
    });
    await tauri.event.listen<{ requestId: string; cancelled: boolean }>("chat-done", ({ payload }) => {
      const run = active;
      if (!run || run.id !== payload.requestId) return;
      run.done = true;
      run.cancelled = Boolean(payload?.cancelled);
      if (run.returned) finish(run);
    });
    listenersReady = true;
    updateToggle();
  } catch (error) {
    console.error("chat events", error);
    status.textContent = "暂时无法接收回复";
  }
}

function reportError(error: unknown) {
  status.textContent = String(error);
  orbShell.title = String(error);
  console.error(error);
}

window.addEventListener("pagehide", () => {
  disposeOrb();
}, { once: true });

// —— 左键按住拖动：无边框窗口用原生拖动（短按仍是点击）——
// 等移动超过阈值再交给原生窗口，短按、键盘激活与拖动各自只触发一次。
let pressed: { x: number; y: number } | undefined;
let dragged = false;
orbShell.addEventListener("pointerdown", (event) => {
  if (!event.isPrimary || event.button !== 0) return;
  dragged = false;
  pressed = { x: event.clientX, y: event.clientY };
  orbShell.setPointerCapture(event.pointerId);
});
orbShell.addEventListener("pointermove", (event) => {
  if (!pressed || !event.isPrimary || !(event.buttons & 1)) return;
  if (Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y) < 5) return;
  dragged = true;
  pressed = undefined;
  invokeVoice("start_drag");
});
orbShell.addEventListener("lostpointercapture", () => { pressed = undefined; });
orbShell.addEventListener("click", (event) => {
  if (!dragged || event.detail === 0) {
    invokeVoice(!reply.hidden || backendState === "sleep" ? "wake" : "cancel_wake");
  }
});

input.addEventListener("compositionstart", () => { composing = true; });
input.addEventListener("compositionend", () => { composing = false; });
input.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.isComposing || composing || event.keyCode === 229) return;
  event.preventDefault();
  if (!event.repeat) form.requestSubmit();
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (composing || !text || active) return;
  void submitQuestion(text);
});

closeReply.addEventListener("click", () => {
  hideReply();
  status.textContent = "回复已收起";
  input.focus();
});

toggle.addEventListener("click", () => {
  if (!reply.hidden) {
    hideReply();
  } else if (hasAnswer) {
    reply.hidden = false;
    updateToggle();
    if (displayed) reveal(displayed);
  }
});

updateToggle();
void connect();
