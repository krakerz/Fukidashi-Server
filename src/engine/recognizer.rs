//! manga-ocr (ViT encoder + BERT-ja character decoder) with beam search.

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use image::{GrayImage, RgbImage, imageops};
use ort::session::Session;
use ort::value::{Tensor, TensorRef};

use super::text::post_process;

/// ViT input side.
const SIDE: usize = 224;
/// `[CLS]`, the decoder start token.
const START_ID: i64 = 2;
/// `[SEP]`, the end-of-sequence token.
const END_ID: i64 = 3;
/// Tokens below this id are specials (`[PAD] [UNK] [CLS] [SEP] [MASK]`).
const FIRST_REAL_ID: usize = 5;
/// Decoding stops here (manga-ocr `max_length`).
const MAX_TOKENS: usize = 300;
/// manga-ocr's generation config forbids repeating any 3-gram.
const NO_REPEAT_NGRAM: usize = 3;

/// Recognises one text block crop at a time (with optional encoder batching).
pub struct Recognizer {
    encoder: Session,
    decoder: Session,
    vocab: Vec<String>,
    beams: usize,
    encoder_batch_size: Arc<AtomicUsize>,
}

/// Score used to push a candidate out of every top-k (`-1e9` in Hugging Face).
const NEG: f32 = -1.0e9;
/// manga-ocr generation config `length_penalty`.
const LENGTH_PENALTY: f32 = 2.0;

struct Hyp {
    ids: Vec<i64>,
    score: f32,
}

struct Finished {
    ids: Vec<i64>,
    norm: f32,
    raw: f32,
    filled: bool,
}

impl Finished {
    fn empty() -> Self {
        Self {
            ids: vec![START_ID],
            norm: NEG,
            raw: NEG,
            filled: false,
        }
    }
}

fn adjusted_score(score: f32, hit: bool) -> f32 {
    if hit { score + NEG } else { score }
}

pub struct Recognised {
    pub text: String,
    /// Mean probability of the chosen tokens.
    pub conf: f32,
}

impl Recognizer {
    pub fn new(
        encoder: Session,
        decoder: Session,
        vocab_path: &Path,
        beams: usize,
    ) -> Result<Self> {
        let vocab = fs::read_to_string(vocab_path)
            .with_context(|| format!("reading {}", vocab_path.display()))?
            .lines()
            .map(str::to_owned)
            .collect();
        Ok(Self {
            encoder,
            decoder,
            vocab,
            beams: beams.max(1),
            encoder_batch_size: Arc::new(AtomicUsize::new(1)),
        })
    }

    #[must_use]
    pub fn with_encoder_batch_size(mut self, batch_size: Arc<AtomicUsize>) -> Self {
        self.encoder_batch_size = batch_size;
        self
    }

    pub fn recognise_batch(&mut self, crops: &[RgbImage]) -> Result<Vec<Recognised>> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let batch_size = self.encoder_batch_size.load(Ordering::Relaxed).max(1);
        if batch_size <= 1 || crops.len() == 1 {
            return crops.iter().map(|c| self.recognise(c)).collect();
        }
        let mut out = Vec::with_capacity(crops.len());
        for chunk in crops.chunks(batch_size) {
            if chunk.len() == 1 {
                out.push(self.recognise(&chunk[0])?);
                continue;
            }
            match self.recognise_chunk(chunk) {
                Ok(recs) => out.extend(recs),
                Err(e) => {
                    tracing::warn!(
                        batch = chunk.len(),
                        error = %format!("{e:#}"),
                        "batched manga-ocr encoder failed; falling back to single-crop recognition"
                    );
                    self.encoder_batch_size.store(1, Ordering::Relaxed);
                    for crop in chunk {
                        out.push(self.recognise(crop)?);
                    }
                }
            }
        }
        Ok(out)
    }

    fn recognise_chunk(&mut self, crops: &[RgbImage]) -> Result<Vec<Recognised>> {
        let n = crops.len();
        let plane = 3 * SIDE * SIDE;
        let mut pixels = Vec::with_capacity(n * plane);
        for crop in crops {
            pixels.extend(preprocess(crop));
        }
        let enc_out = self.encoder.run(
            ort::inputs!["pixel_values" => Tensor::from_array(([n, 3, SIDE, SIDE], pixels))?],
        )?;
        let (shape, hidden) = enc_out["last_hidden_state"].try_extract_tensor::<f32>()?;
        if shape.len() < 3 || shape[0] != n as i64 || shape[1] < 0 || shape[2] < 0 {
            bail!("unexpected batched encoder hidden state shape {shape:?}");
        }
        let seq_len = shape[1] as usize;
        let hidden_dim = shape[2] as usize;
        let stride = seq_len.saturating_mul(hidden_dim);
        let expected = n.saturating_mul(stride);
        if hidden.len() < expected {
            bail!(
                "unexpected batched encoder hidden state length {}, expected at least {expected}",
                hidden.len()
            );
        }
        let hidden = hidden.to_vec();
        drop(enc_out);

        let hidden_shape = [1usize, seq_len, hidden_dim];
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let slice = &hidden[i * stride..(i + 1) * stride];
            let (ids, conf) = if self.beams > 1 {
                self.beam_search(slice, hidden_shape)?
            } else {
                self.greedy(slice, hidden_shape)?
            };
            results.push(Recognised {
                text: post_process(&self.decode(&ids)),
                conf,
            });
        }
        Ok(results)
    }

    pub fn recognise(&mut self, crop: &RgbImage) -> Result<Recognised> {
        let pixels = preprocess(crop);
        let enc_out = self.encoder.run(
            ort::inputs!["pixel_values" => Tensor::from_array(([1usize, 3, SIDE, SIDE], pixels))?],
        )?;
        let (shape, hidden) = enc_out["last_hidden_state"].try_extract_tensor::<f32>()?;
        if shape.len() < 3 || shape[1] < 0 || shape[2] < 0 {
            bail!("unexpected encoder hidden state shape {shape:?}");
        }
        let hidden_shape = [1usize, shape[1] as usize, shape[2] as usize];
        let expected_hidden = hidden_shape[1].saturating_mul(hidden_shape[2]);
        if hidden.len() < expected_hidden {
            bail!(
                "unexpected encoder hidden state length {}, expected at least {expected_hidden}",
                hidden.len()
            );
        }
        let hidden = hidden.to_vec();
        drop(enc_out);

        let (ids, conf) = if self.beams > 1 {
            self.beam_search(&hidden, hidden_shape)?
        } else {
            self.greedy(&hidden, hidden_shape)?
        };
        Ok(Recognised {
            text: post_process(&self.decode(&ids)),
            conf,
        })
    }

    /// Argmax decoding with the 3-gram repeat ban.
    fn greedy(&mut self, hidden: &[f32], hidden_shape: [usize; 3]) -> Result<(Vec<i64>, f32)> {
        let mut ids: Vec<i64> = vec![START_ID];
        let mut prob_sum = 0.0f32;
        while ids.len() < MAX_TOKENS {
            let input_ids = TensorRef::from_array_view(([1usize, ids.len()], ids.as_slice()))?;
            let enc_states = TensorRef::from_array_view((hidden_shape, hidden))?;
            let out = self.decoder.run(ort::inputs![
                "input_ids" => input_ids,
                "encoder_hidden_states" => enc_states,
            ])?;
            let (lshape, logits) = out["logits"].try_extract_tensor::<f32>()?;
            if lshape.len() < 3 || lshape[2] <= 0 {
                bail!("unexpected decoder logits shape {lshape:?}");
            }
            let vocab = lshape[2] as usize;
            let start = (ids.len() - 1).saturating_mul(vocab);
            let end = ids.len().saturating_mul(vocab);
            let last = logits.get(start..end).ok_or_else(|| {
                anyhow::anyhow!("decoder logits out of bounds: len {}", logits.len())
            })?;
            if last.iter().any(|v| !v.is_finite()) {
                bail!("non-finite decoder logits");
            }
            let banned = banned_tokens(&ids);
            let mut best = (usize::MAX, f32::NEG_INFINITY);
            for (i, &v) in last.iter().enumerate() {
                if !banned.contains(&(i as i64)) && v > best.1 {
                    best = (i, v);
                }
            }
            // Softmax probability of the chosen token (over all logits).
            let max = last.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denom: f32 = last.iter().map(|v| (v - max).exp()).sum();
            prob_sum += (best.1 - max).exp() / denom;
            let next = best.0 as i64;
            ids.push(next);
            if next == END_ID {
                break;
            }
        }
        let steps = (ids.len() - 1).max(1);
        Ok((ids, prob_sum / steps as f32))
    }

    /// Beam search as in Hugging Face `generate` with manga-ocr's generation
    /// config (4 beams, length penalty 2.0, early stopping, 3-gram repeat ban).
    fn beam_search(&mut self, hidden: &[f32], hidden_shape: [usize; 3]) -> Result<(Vec<i64>, f32)> {
        let n = self.beams;
        let batched: Vec<f32> = (0..n).flat_map(|_| hidden.iter().copied()).collect();
        let batched_shape = [n, hidden_shape[1], hidden_shape[2]];
        let mut running: Vec<Hyp> = (0..n)
            .map(|i| Hyp {
                ids: vec![START_ID],
                score: if i == 0 { 0.0 } else { NEG },
            })
            .collect();
        // Finished slots: (ids, length-normalised score, raw log-prob sum, filled).
        let mut finished: Vec<Finished> = (0..n).map(|_| Finished::empty()).collect();
        let mut unsatisfied = true;
        loop {
            let cur_len = running[0].ids.len();
            let flat: Vec<i64> = running.iter().flat_map(|h| h.ids.iter().copied()).collect();
            let input_ids = TensorRef::from_array_view(([n, cur_len], flat.as_slice()))?;
            let enc_states = TensorRef::from_array_view((batched_shape, batched.as_slice()))?;
            let out = self.decoder.run(ort::inputs![
                "input_ids" => input_ids,
                "encoder_hidden_states" => enc_states,
            ])?;
            let (lshape, logits) = out["logits"].try_extract_tensor::<f32>()?;
            if lshape.len() < 3 || lshape[2] <= 0 {
                bail!("unexpected decoder logits shape {lshape:?}");
            }
            let vocab = lshape[2] as usize;
            // All (beam, token) continuations with accumulated log-probs.
            let mut all: Vec<(f32, usize, usize)> = Vec::with_capacity(n * vocab);
            for (b, hyp) in running.iter().enumerate() {
                let start = (b * cur_len + cur_len - 1).saturating_mul(vocab);
                let end = (b * cur_len + cur_len).saturating_mul(vocab);
                let row = logits.get(start..end).ok_or_else(|| {
                    anyhow::anyhow!("decoder logits out of bounds: len {}", logits.len())
                })?;
                if row.iter().any(|v| !v.is_finite()) {
                    bail!("non-finite decoder logits");
                }
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let log_denom = row.iter().map(|v| (v - max).exp()).sum::<f32>().ln() + max;
                let banned = banned_tokens(&hyp.ids);
                for (t, &v) in row.iter().enumerate() {
                    let lp = if banned.contains(&(t as i64)) {
                        f32::NEG_INFINITY
                    } else {
                        v - log_denom
                    };
                    all.push((lp + hyp.score, b, t));
                }
            }
            drop(out);
            // Top `2 * n` continuations, best first (stable for ties).
            let keep = 2 * n;
            all.select_nth_unstable_by(keep - 1, |a, b| b.0.total_cmp(&a.0));
            all.truncate(keep);
            all.sort_by(|a, b| b.0.total_cmp(&a.0));
            let hits: Vec<bool> = all
                .iter()
                .map(|&(_, _, t)| t as i64 == END_ID || cur_len + 1 >= MAX_TOKENS)
                .collect();

            // Next running beams: best `n` continuations that did not just finish.
            let mut order: Vec<usize> = (0..keep).collect();
            let adjusted = |i: usize| all[i].0 + if hits[i] { NEG } else { 0.0 };
            order.sort_by(|&a, &b| adjusted(b).total_cmp(&adjusted(a)));
            let next_running: Vec<Hyp> = order[..n]
                .iter()
                .map(|&i| {
                    let (score, b, t) = all[i];
                    let mut ids = running[b].ids.clone();
                    ids.push(t as i64);
                    Hyp {
                        ids,
                        score: adjusted_score(score, hits[i]),
                    }
                })
                .collect();

            // Finished hypotheses: only the top `n` continuations can finish.
            let all_full = finished.iter().all(|f| f.filled);
            let mut merged = std::mem::take(&mut finished);
            for (i, &(score, b, t)) in all.iter().enumerate() {
                let just_finished = hits[i] && i < n;
                let mut ids = running[b].ids.clone();
                ids.push(t as i64);
                let mut norm = score / (cur_len as f32).powf(LENGTH_PENALTY);
                if all_full || !unsatisfied || !just_finished {
                    norm += NEG;
                }
                merged.push(Finished {
                    ids,
                    norm,
                    raw: score,
                    filled: just_finished,
                });
            }
            merged.sort_by(|a, b| b.norm.total_cmp(&a.norm));
            merged.truncate(n);
            finished = merged;
            running = next_running;

            let new_len = cur_len + 1;
            let best_possible = running[0].score / ((new_len - 1) as f32).powf(LENGTH_PENALTY);
            let any_filled = finished.iter().any(|f| f.filled);
            let worst_finished = if any_filled {
                finished
                    .iter()
                    .map(|f| f.norm)
                    .fold(f32::INFINITY, f32::min)
            } else {
                NEG
            };
            unsatisfied = unsatisfied && best_possible > worst_finished;
            let all_filled = finished.iter().all(|f| f.filled);
            if !unsatisfied || all_filled || hits.iter().all(|&h| h) {
                break;
            }
        }
        let best = &finished[0];
        let steps = (best.ids.len() - 1).max(1);
        let conf = (best.raw / steps as f32).exp();
        Ok((best.ids.clone(), conf))
    }

    fn decode(&self, ids: &[i64]) -> String {
        let mut s = String::new();
        for &id in ids {
            let id = id as usize;
            if id < FIRST_REAL_ID {
                continue;
            }
            if let Some(tok) = self.vocab.get(id) {
                s.push_str(tok.strip_prefix("##").unwrap_or(tok));
            }
        }
        s
    }
}

/// Tokens that would complete a repeated 3-gram (`no_repeat_ngram_size`).
fn banned_tokens(ids: &[i64]) -> Vec<i64> {
    let n = NO_REPEAT_NGRAM;
    if ids.len() + 1 < n {
        return Vec::new();
    }
    let prefix = &ids[ids.len() - (n - 1)..];
    ids.windows(n)
        .filter(|w| &w[..n - 1] == prefix)
        .map(|w| w[n - 1])
        .collect()
}

/// Gray -> RGB, bilinear resize to 224x224, normalise to -1..1, NCHW.
fn preprocess(crop: &RgbImage) -> Vec<f32> {
    let gray: GrayImage = imageops::grayscale(crop);
    let small = imageops::resize(
        &gray,
        SIDE as u32,
        SIDE as u32,
        imageops::FilterType::Triangle,
    );
    let plane = SIDE * SIDE;
    let mut data = vec![0.0f32; 3 * plane];
    for (i, px) in small.pixels().enumerate() {
        let v = (f32::from(px[0]) / 255.0 - 0.5) / 0.5;
        for c in 0..3 {
            data[c * plane + i] = v;
        }
    }
    data
}

#[cfg(test)]
mod tests {
    use super::banned_tokens;

    #[test]
    fn bans_repeating_trigram() {
        // ... 7 8 9 ... 7 8 -> 9 would repeat the trigram.
        assert_eq!(banned_tokens(&[2, 7, 8, 9, 5, 7, 8]), vec![9]);
        assert!(banned_tokens(&[2, 7]).is_empty());
    }
}
