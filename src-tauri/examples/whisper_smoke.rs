use std::{env, process};

use hound::WavReader;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

fn main() {
    let mut args = env::args().skip(1);
    let model_path = args.next().unwrap_or_else(|| {
        eprintln!("usage: whisper_smoke <ggml-model> <wav-file>");
        process::exit(2);
    });
    let wav_path = args.next().unwrap_or_else(|| {
        eprintln!("usage: whisper_smoke <ggml-model> <wav-file>");
        process::exit(2);
    });

    let mut reader = WavReader::open(&wav_path).expect("WAVを開けません");
    let spec = reader.spec();
    assert_eq!(spec.channels, 1, "mono WAVが必要です");
    assert_eq!(spec.sample_rate, 16_000, "16kHz WAVが必要です");
    let samples = reader
        .samples::<i16>()
        .map(|sample| sample.expect("WAVサンプルを読めません") as f32 / i16::MAX as f32)
        .collect::<Vec<_>>();

    let context = WhisperContext::new_with_params(model_path, WhisperContextParameters::default())
        .expect("GGMLモデルをロードできません");
    let mut state = context
        .create_state()
        .expect("Whisper stateを作成できません");
    let mut params = FullParams::new(SamplingStrategy::BeamSearch {
        beam_size: 1,
        patience: -1.0,
    });
    params.set_n_threads(12);
    params.set_language(Some("auto"));
    params.set_detect_language(false);
    params.set_translate(false);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    state
        .full(params, &samples)
        .expect("Whisper推論に失敗しました");

    let text = state
        .as_iter()
        .map(|segment| segment.to_string())
        .collect::<String>()
        .trim()
        .to_owned();
    let language = whisper_rs::get_lang_str(state.full_lang_id_from_state());
    println!("language={language:?}");
    println!("text={text}");
}
