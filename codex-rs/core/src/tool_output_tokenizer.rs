//! Loads the served model's tokenizer so tool output budgets count real tokens.

use codex_protocol::error::CodexErr;
use codex_protocol::error::Result as CodexResult;
use codex_utils_absolute_path::AbsolutePathBuf;
use codex_utils_string::TokenCounter;
use codex_utils_string::install_token_counter;
use tokenizers::Tokenizer;

struct HuggingFaceTokenCounter(Tokenizer);

impl TokenCounter for HuggingFaceTokenCounter {
    fn token_end_offsets(&self, text: &str) -> Vec<usize> {
        match self.0.encode(text, /*add_special_tokens*/ false) {
            Ok(encoding) => encoding.get_offsets().iter().map(|(_, end)| *end).collect(),
            Err(error) => {
                tracing::warn!(%error, "tokenizer failed; retaining a byte-based estimate");
                (1..=codex_utils_string::approx_token_count(text))
                    .map(|token| (token * 4).min(text.len()))
                    .collect()
            }
        }
    }
}

/// Installs the configured tokenizer. A bad path is fatal because silently falling back to the
/// estimate would change what the agent sees between runs.
pub(crate) fn install(path: Option<&AbsolutePathBuf>) -> CodexResult<()> {
    let Some(path) = path else {
        return Ok(());
    };
    let tokenizer = Tokenizer::from_file(path.as_path()).map_err(|error| {
        CodexErr::Fatal(format!(
            "failed to load tool_output_tokenizer_path {}: {error}",
            path.display()
        ))
    })?;
    install_token_counter(Box::new(HuggingFaceTokenCounter(tokenizer)));
    Ok(())
}
