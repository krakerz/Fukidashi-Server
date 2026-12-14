//! Pinned model files and their download.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tracing::info;

/// Path of the detector below the models directory.
pub const CTD: &str = "ctd/comic-text-detector.onnx";
/// Path of the manga-ocr encoder below the models directory.
pub const ENCODER: &str = "mocr/encoder_model.onnx";
/// Path of the manga-ocr decoder below the models directory.
pub const DECODER: &str = "mocr/decoder_model.onnx";
/// Path of the manga-ocr vocabulary below the models directory.
pub const VOCAB: &str = "mocr/vocab.txt";
/// Path of the speech-bubble detector below the models directory.
pub const BUBBLE_DET: &str = "bubble/detector-v4-s_int8.onnx";

/// Path of the optional LaMa inpainting model below the models directory.
pub const LAMA: &str = "lama/lama-manga_fp16.onnx";

/// A downloadable model file pinned by checksum.
#[derive(Debug, Clone, Copy)]
pub struct ModelFile {
    /// Path relative to the models directory.
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
}

/// Every file the engine needs (Apache-2.0 exports on Hugging Face).
pub const MODEL_FILES: [ModelFile; 5] = [
    ModelFile {
        name: CTD,
        url: "https://huggingface.co/mayocream/comic-text-detector-onnx/resolve/main/comic-text-detector.onnx",
        sha256: "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f",
    },
    ModelFile {
        name: ENCODER,
        url: "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/encoder_model.onnx",
        sha256: "15fa8155fe9bc1a7d25d9bb353debaa4def033d0174e907dbd2dd6d995def85f",
    },
    ModelFile {
        name: DECODER,
        url: "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/decoder_model.onnx",
        sha256: "ef7765261e9d1cdc34d89356986c2bbc2a082897f753a89605ae80fdfa61f5e8",
    },
    ModelFile {
        name: VOCAB,
        url: "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/vocab.txt",
        sha256: "5cb5c5586d98a2f331d9f8828e4586479b0611bfba5d8c3b6dadffc84d6a36a3",
    },
    ModelFile {
        name: BUBBLE_DET,
        url: "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector-v4-s_int8.onnx",
        sha256: "5fe9e4f576e49d4e7e8b0e029d6d3cdc252abd4694113e1cae120e62c931ea79",
    },
];

/// Fetched only when inpainting is enabled (weights: Liiesl lama-manga, fp16).
pub const OPTIONAL_MODEL_FILES: [ModelFile; 1] = [ModelFile {
    name: LAMA,
    url: "https://huggingface.co/Liiesl/lama-manga-onnx-quant/resolve/main/lama-manga_fp16.onnx",
    sha256: "043946afd8c66db5680a76266a4fd5269149a7a91f6d45357b63fb429e340e1e",
}];

/// Whether to hit the network for missing files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fetch {
    Online,
    /// Only report what is missing.
    Offline,
}

/// Hex sha256 of a file, read in chunks.
fn file_sha256(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Whether `path` exists with the pinned checksum.
fn is_valid(path: &Path, file: &ModelFile) -> bool {
    path.is_file() && file_sha256(path).is_ok_and(|h| h == file.sha256)
}

/// Makes sure every model file (plus the optional inpainting one when `inpaint`)
/// is present and matches its checksum, downloading missing or corrupt ones.
///
/// # Errors
/// Offline with files missing, a failed download, or a checksum mismatch after download.
pub async fn ensure(models_dir: &Path, fetch: Fetch, inpaint: bool) -> Result<()> {
    let optional: &[ModelFile] = if inpaint { &OPTIONAL_MODEL_FILES } else { &[] };
    let mut missing = Vec::new();
    for file in MODEL_FILES.iter().chain(optional) {
        let path = models_dir.join(file.name);
        let ok = {
            let path = path.clone();
            let file = *file;
            tokio::task::spawn_blocking(move || is_valid(&path, &file)).await?
        };
        if !ok {
            missing.push(file);
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    if fetch == Fetch::Offline {
        let names: Vec<&str> = missing.iter().map(|f| f.name).collect();
        bail!(
            "models missing or corrupt in {}: {} (run `fukidashi-server models fetch`)",
            models_dir.display(),
            names.join(", ")
        );
    }
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .build()?;
    for file in missing {
        download(&client, models_dir, file).await?;
    }
    Ok(())
}

async fn download(client: &reqwest::Client, models_dir: &Path, file: &ModelFile) -> Result<()> {
    let dest: PathBuf = models_dir.join(file.name);
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let tmp = dest.with_extension("part");
    info!(file = file.name, "downloading model");
    let response = client
        .get(file.url)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .with_context(|| format!("downloading {}", file.url))?;
    let total = response.content_length();
    let mut out = tokio::fs::File::create(&tmp).await?;
    let mut hasher = Sha256::new();
    let mut stream = response.bytes_stream();
    let (mut got, mut next_log) = (0u64, 0u64);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.with_context(|| format!("downloading {}", file.url))?;
        hasher.update(&chunk);
        out.write_all(&chunk).await?;
        got += chunk.len() as u64;
        if got >= next_log {
            info!(
                file = file.name,
                mb = got >> 20,
                total_mb = total.map(|t| t >> 20),
                "progress"
            );
            next_log = got + (50 << 20);
        }
    }
    out.flush().await?;
    drop(out);
    let digest = hex::encode(hasher.finalize());
    if digest != file.sha256 {
        let _ = tokio::fs::remove_file(&tmp).await;
        bail!("{}: sha256 mismatch (got {digest})", file.name);
    }
    tokio::fs::rename(&tmp, &dest).await?;
    info!(file = file.name, "model ready");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_check_detects_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vocab.txt");
        std::fs::write(&path, b"hello").unwrap();
        let good = ModelFile {
            name: "vocab.txt",
            url: "",
            // sha256("hello")
            sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
        };
        assert!(is_valid(&path, &good));
        let bad = ModelFile {
            sha256: "00",
            ..good
        };
        assert!(!is_valid(&path, &bad));
        assert!(!is_valid(&dir.path().join("none"), &good));
    }

    #[tokio::test]
    async fn offline_lists_missing_files() {
        let dir = tempfile::tempdir().unwrap();
        let err = ensure(dir.path(), Fetch::Offline, false).await.unwrap_err();
        assert!(err.to_string().contains("comic-text-detector.onnx"));
        assert!(!err.to_string().contains("lama"));
        let err = ensure(dir.path(), Fetch::Offline, true).await.unwrap_err();
        assert!(err.to_string().contains("lama-manga_fp16.onnx"));
    }
}
