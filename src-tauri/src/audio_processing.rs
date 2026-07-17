use std::collections::VecDeque;

#[derive(Debug, Clone, PartialEq)]
pub enum VadEvent {
    SpeechStarted,
    SpeechEnded(Option<Vec<f32>>),
}

#[derive(Debug)]
pub struct EnergyVad {
    threshold: f32,
    silence_frames: usize,
    max_samples: usize,
    min_samples: usize,
    pre_roll_capacity: usize,
    pre_roll: VecDeque<f32>,
    utterance: Vec<f32>,
    speaking: bool,
    silent_frames: usize,
}

impl EnergyVad {
    pub fn new(
        sample_rate: u32,
        frame_ms: u32,
        threshold: f32,
        silence_ms: u32,
        pre_roll_ms: u32,
        max_utterance_ms: u32,
        min_utterance_ms: u32,
    ) -> Self {
        let silence_frames = silence_ms.div_ceil(frame_ms).max(1) as usize;
        let samples_for =
            |milliseconds: u32| ((sample_rate as u64 * milliseconds as u64) / 1_000) as usize;
        Self {
            threshold,
            silence_frames,
            max_samples: samples_for(max_utterance_ms),
            min_samples: samples_for(min_utterance_ms),
            pre_roll_capacity: samples_for(pre_roll_ms),
            pre_roll: VecDeque::new(),
            utterance: Vec::new(),
            speaking: false,
            silent_frames: 0,
        }
    }

    #[cfg(test)]
    pub fn is_speaking(&self) -> bool {
        self.speaking
    }

    pub fn process_frame(&mut self, frame: &[f32]) -> Vec<VadEvent> {
        let score = normalized_energy_score(frame);
        let active = score >= self.threshold && score > 0.0;
        let mut events = Vec::new();

        if !self.speaking {
            if active {
                self.speaking = true;
                self.silent_frames = 0;
                self.utterance.reserve(self.pre_roll.len() + frame.len());
                self.utterance.extend(self.pre_roll.drain(..));
                self.utterance.extend_from_slice(frame);
                events.push(VadEvent::SpeechStarted);
            } else {
                self.push_pre_roll(frame);
            }
            return events;
        }

        self.utterance.extend_from_slice(frame);
        if active {
            self.silent_frames = 0;
        } else {
            self.silent_frames = self.silent_frames.saturating_add(1);
        }

        if self.silent_frames >= self.silence_frames || self.utterance.len() >= self.max_samples {
            let utterance = std::mem::take(&mut self.utterance);
            self.speaking = false;
            self.silent_frames = 0;
            self.pre_roll.clear();
            let accepted = (utterance.len() >= self.min_samples).then_some(utterance);
            events.push(VadEvent::SpeechEnded(accepted));
        }
        events
    }

    #[cfg(test)]
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        if !self.speaking {
            return None;
        }
        self.speaking = false;
        self.silent_frames = 0;
        let utterance = std::mem::take(&mut self.utterance);
        (utterance.len() >= self.min_samples).then_some(utterance)
    }

    fn push_pre_roll(&mut self, frame: &[f32]) {
        self.pre_roll.extend(frame.iter().copied());
        while self.pre_roll.len() > self.pre_roll_capacity {
            self.pre_roll.pop_front();
        }
    }
}

pub fn normalized_energy_score(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let mean_square = frame
        .iter()
        .map(|sample| {
            let finite = if sample.is_finite() { *sample } else { 0.0 };
            finite * finite
        })
        .sum::<f32>()
        / frame.len() as f32;
    (mean_square.sqrt() / 0.05).clamp(0.0, 1.0)
}

pub fn mix_interleaved_to_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return samples.to_vec();
    }
    samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

#[derive(Debug)]
pub struct LinearResampler {
    source_rate: u32,
    target_rate: u32,
    position: f64,
    buffer: Vec<f32>,
}

impl LinearResampler {
    pub fn new(source_rate: u32, target_rate: u32) -> Self {
        Self {
            source_rate,
            target_rate,
            position: 0.0,
            buffer: Vec::new(),
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if self.source_rate == self.target_rate {
            return samples.to_vec();
        }
        self.buffer.extend_from_slice(samples);
        let step = self.source_rate as f64 / self.target_rate as f64;
        let mut output = Vec::new();
        while self.position + 1.0 < self.buffer.len() as f64 {
            let index = self.position.floor() as usize;
            let fraction = (self.position - index as f64) as f32;
            let sample = self.buffer[index] * (1.0 - fraction) + self.buffer[index + 1] * fraction;
            output.push(sample);
            self.position += step;
        }
        let consumed = self.position.floor() as usize;
        if consumed > 0 {
            self.buffer.drain(..consumed.min(self.buffer.len()));
            self.position -= consumed as f64;
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vad(threshold: f32, silence_ms: u32, min_ms: u32) -> EnergyVad {
        EnergyVad::new(16_000, 20, threshold, silence_ms, 40, 30_000, min_ms)
    }

    #[test]
    fn silence_does_not_start_speech() {
        let mut detector = vad(0.5, 40, 20);
        assert!(detector.process_frame(&[0.0; 320]).is_empty());
        assert!(!detector.is_speaking());
    }

    #[test]
    fn loud_frame_starts_speech() {
        let mut detector = vad(0.5, 40, 20);
        assert_eq!(
            detector.process_frame(&[0.05; 320]),
            vec![VadEvent::SpeechStarted]
        );
        assert!(detector.is_speaking());
    }

    #[test]
    fn required_silence_ends_speech() {
        let mut detector = vad(0.5, 40, 20);
        detector.process_frame(&[0.05; 320]);
        assert!(detector.process_frame(&[0.0; 320]).is_empty());
        let events = detector.process_frame(&[0.0; 320]);
        assert!(matches!(
            events.as_slice(),
            [VadEvent::SpeechEnded(Some(_))]
        ));
    }

    #[test]
    fn short_utterance_is_discarded() {
        let mut detector = vad(0.5, 20, 200);
        detector.process_frame(&[0.05; 320]);
        let events = detector.process_frame(&[0.0; 320]);
        assert_eq!(events, vec![VadEvent::SpeechEnded(None)]);
    }

    #[test]
    fn pre_roll_is_included_in_utterance() {
        let mut detector = vad(0.5, 20, 20);
        detector.process_frame(&[0.01; 320]);
        detector.process_frame(&[0.01; 320]);
        detector.process_frame(&[0.05; 320]);
        let events = detector.process_frame(&[0.0; 320]);
        let VadEvent::SpeechEnded(Some(audio)) = &events[0] else {
            panic!("expected accepted utterance")
        };
        assert_eq!(audio.len(), 1_280);
    }

    #[test]
    fn flush_returns_active_utterance() {
        let mut detector = vad(0.5, 100, 20);
        detector.process_frame(&[0.05; 320]);
        assert_eq!(detector.flush().unwrap().len(), 320);
        assert!(!detector.is_speaking());
    }

    #[test]
    fn mono_mix_averages_channels() {
        assert_eq!(
            mix_interleaved_to_mono(&[1.0, -1.0, 0.5, 0.25], 2),
            vec![0.0, 0.375]
        );
    }

    #[test]
    fn identity_resampler_preserves_samples() {
        let mut resampler = LinearResampler::new(16_000, 16_000);
        assert_eq!(resampler.push(&[0.1, 0.2, 0.3]), vec![0.1, 0.2, 0.3]);
    }

    #[test]
    fn downsampler_produces_expected_rate() {
        let mut resampler = LinearResampler::new(48_000, 16_000);
        let output = resampler.push(&vec![0.25; 4_800]);
        assert!((1_599..=1_600).contains(&output.len()));
        assert!(output.iter().all(|sample| (*sample - 0.25).abs() < 0.0001));
    }
}
