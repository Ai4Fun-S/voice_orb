//! 托盘使用设计稿中的声纹图标，活动状态只给外圈着色。
use pipeline::State;
use tauri::image::Image;

pub fn orb_icon(state: State) -> Image<'static> {
    let icon = tauri::include_image!("icons/voice-orb-tray.png");
    if state == State::Sleep {
        return icon;
    }
    let color = state_color(state);
    let width = icon.width();
    let radius = width as f32 / 2.0;
    let mut rgba = icon.rgba().to_vec();
    for (index, pixel) in rgba.chunks_exact_mut(4).enumerate() {
        let x = (index as u32 % width) as f32 + 0.5 - radius;
        let y = (index as u32 / width) as f32 + 0.5 - radius;
        if pixel[3] > 0 && x * x + y * y > (0.69 * radius).powi(2) {
            pixel[..3].copy_from_slice(&color);
        }
    }
    Image::new_owned(rgba, width, icon.height())
}

/// 状态 → 图标颜色。
fn state_color(state: State) -> [u8; 3] {
    match state {
        State::Sleep => [100, 120, 175],     // 休眠：蓝灰
        State::Awake => [120, 165, 225],     // 唤醒：浅蓝
        State::Listening => [70, 190, 120],  // 聆听：绿
        State::Thinking => [70, 140, 250],   // 思考：蓝
        State::Speaking => [50, 200, 250],   // 说话：亮青
    }
}
