//! Utilities for truncating large chunks of output while preserving a prefix
//! and suffix on UTF-8 boundaries.

use std::ops::Range;
use std::sync::OnceLock;

const APPROX_BYTES_PER_TOKEN: usize = 4;
/// Upper bound used to size the windows tokenized around each end of a long string.
const MAX_BYTES_PER_TOKEN: usize = 64;

/// Exact tokenizer for the served model. Without one, budgets use the 4-bytes-per-token estimate.
pub trait TokenCounter: Send + Sync {
    /// Returns the end byte offset of every token in `text`, in ascending order.
    fn token_end_offsets(&self, text: &str) -> Vec<usize>;
}

static TOKEN_COUNTER: OnceLock<Box<dyn TokenCounter>> = OnceLock::new();

/// Installs the process-wide tokenizer. Returns `false` if one is already installed.
pub fn install_token_counter(counter: Box<dyn TokenCounter>) -> bool {
    TOKEN_COUNTER.set(counter).is_ok()
}

/// Token cost of `text`: exact with an installed tokenizer, otherwise the byte-based estimate.
pub fn budget_token_count(text: &str) -> usize {
    match TOKEN_COUNTER.get() {
        Some(counter) => counter.token_end_offsets(text).len(),
        None => approx_token_count(text),
    }
}

/// Replaces one UTF-8-aligned range with a notice. Callers can apply the same
/// edit to annotated text without losing the sources of the retained slices.
pub struct TextTruncation {
    pub removed: Range<usize>,
    pub marker: String,
}

impl TextTruncation {
    /// Applies this edit to the string it was planned from.
    pub fn apply(&self, original: &str) -> String {
        assemble_truncated_output(
            &original[..self.removed.start],
            &original[self.removed.end..],
            &self.marker,
        )
    }
}

/// Plans the existing head/tail token truncation. The marker is outside the
/// retained-text budget, just as it is in [`truncate_middle_with_token_budget`].
pub fn plan_token_truncation(s: &str, max_tokens: usize) -> Option<TextTruncation> {
    if let Some(counter) = TOKEN_COUNTER.get() {
        return plan_counted_truncation(counter.as_ref(), s, max_tokens);
    }
    let max_bytes = approx_bytes_for_tokens(max_tokens);
    if s.len() <= max_bytes {
        return None;
    }
    let (left_budget, right_budget) = split_budget(max_bytes);
    let removed = s.floor_char_boundary(left_budget)..s.ceil_char_boundary(s.len() - right_budget);
    let removed_tokens = approx_tokens_from_byte_count(s.len() - max_bytes);
    Some(TextTruncation {
        removed,
        marker: format!("…{removed_tokens} tokens truncated…"),
    })
}

/// Plans a head/tail truncation that keeps exactly `max_tokens` tokens, measured by `counter`.
fn plan_counted_truncation(
    counter: &dyn TokenCounter,
    s: &str,
    max_tokens: usize,
) -> Option<TextTruncation> {
    // Every token covers at least one byte, so short strings need no tokenization.
    if s.len() <= max_tokens {
        return None;
    }
    let left_tokens = max_tokens / 2;
    let right_tokens = max_tokens - left_tokens;
    let window = right_tokens.saturating_mul(MAX_BYTES_PER_TOKEN);

    let (head_end, tail_start, removed_tokens) = if s.len() <= window.saturating_mul(2) {
        let ends = counter.token_end_offsets(s);
        if ends.len() <= max_tokens {
            return None;
        }
        let head_end = left_tokens.checked_sub(1).map_or(0, |index| ends[index]);
        let tail_start = ends[ends.len() - right_tokens - 1];
        (head_end, tail_start, ends.len() - max_tokens)
    } else {
        // Tool output can reach megabytes, so only tokenize what could be retained.
        let head = &s[..s.floor_char_boundary(window)];
        let head_ends = counter.token_end_offsets(head);
        let head_end = left_tokens
            .checked_sub(1)
            .and_then(|index| head_ends.get(index).copied())
            .unwrap_or(0);
        let tail_offset = s.ceil_char_boundary(s.len() - window);
        let tail_ends = counter.token_end_offsets(&s[tail_offset..]);
        let tail_start = tail_ends
            .len()
            .checked_sub(right_tokens + 1)
            .and_then(|index| tail_ends.get(index).copied())
            .map_or(tail_offset, |end| tail_offset + end);
        let kept_bytes = head_end + (s.len() - tail_start);
        let removed_bytes = tail_start.saturating_sub(head_end);
        let removed_tokens = removed_bytes.saturating_mul(max_tokens) / kept_bytes.max(1);
        (head_end, tail_start, removed_tokens)
    };

    let start = s.floor_char_boundary(head_end);
    let end = s.ceil_char_boundary(tail_start.max(start));
    Some(TextTruncation {
        removed: start..end,
        marker: format!("…{removed_tokens} tokens truncated…"),
    })
}

/// Retain at most `max_bytes` from a string's ends and add a character-count
/// marker outside that budget.
///
/// Use [`truncate_middle_with_marker`] when the complete result must fit a hard
/// byte limit.
pub fn truncate_middle_chars(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let (left_budget, right_budget) = split_budget(max_bytes);
    let (removed_chars, left, right) = split_string(s, left_budget, right_budget);
    assemble_truncated_output(left, right, &format!("…{removed_chars} chars truncated…"))
}

/// Truncate the middle of a UTF-8 string so the result, including `marker`, is
/// at most `max_bytes` bytes.
///
/// Returns the original string when it already fits. If the marker itself does
/// not fit, returns the longest original prefix that does.
pub fn truncate_middle_with_marker(s: &str, max_bytes: usize, marker: &str) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }

    let Some(content_budget) = max_bytes.checked_sub(marker.len()) else {
        return s[..s.floor_char_boundary(max_bytes)].to_string();
    };
    let (left_budget, right_budget) = split_budget(content_budget);
    let prefix_end = s.floor_char_boundary(left_budget);
    let suffix_start = s.ceil_char_boundary(s.len().saturating_sub(right_budget));

    assemble_truncated_output(&s[..prefix_end], &s[suffix_start..], marker)
}

/// Truncate the middle of a UTF-8 string to at most `max_tokens` approximate
/// tokens, preserving the beginning and the end. Returns the possibly
/// truncated string and `Some(original_token_count)` if truncation occurred;
/// otherwise returns the original string and `None`.
pub fn truncate_middle_with_token_budget(s: &str, max_tokens: usize) -> (String, Option<u64>) {
    let Some(truncation) = plan_token_truncation(s, max_tokens) else {
        return (s.to_string(), None);
    };
    let truncated = truncation.apply(s);
    let total_tokens = u64::try_from(approx_token_count(s)).unwrap_or(u64::MAX);

    if truncated == s {
        (truncated, None)
    } else {
        (truncated, Some(total_tokens))
    }
}

pub fn approx_token_count(text: &str) -> usize {
    let len = text.len();
    len.saturating_add(APPROX_BYTES_PER_TOKEN.saturating_sub(1)) / APPROX_BYTES_PER_TOKEN
}

pub const fn approx_bytes_for_tokens(tokens: usize) -> usize {
    tokens.saturating_mul(APPROX_BYTES_PER_TOKEN)
}

pub fn approx_tokens_from_byte_count(bytes: usize) -> u64 {
    let bytes_u64 = bytes as u64;
    bytes_u64.saturating_add((APPROX_BYTES_PER_TOKEN as u64).saturating_sub(1))
        / (APPROX_BYTES_PER_TOKEN as u64)
}

fn split_string(s: &str, beginning_bytes: usize, end_bytes: usize) -> (usize, &str, &str) {
    if s.is_empty() {
        return (0, "", "");
    }

    let len = s.len();
    let tail_start_target = len.saturating_sub(end_bytes);
    let mut prefix_end = 0usize;
    let mut suffix_start = len;
    let mut removed_chars = 0usize;
    let mut suffix_started = false;

    for (idx, ch) in s.char_indices() {
        let char_end = idx + ch.len_utf8();
        if char_end <= beginning_bytes {
            prefix_end = char_end;
            continue;
        }

        if idx >= tail_start_target {
            if !suffix_started {
                suffix_start = idx;
                suffix_started = true;
            }
            continue;
        }

        removed_chars = removed_chars.saturating_add(1);
    }

    if suffix_start < prefix_end {
        suffix_start = prefix_end;
    }

    let before = &s[..prefix_end];
    let after = &s[suffix_start..];

    (removed_chars, before, after)
}

fn split_budget(budget: usize) -> (usize, usize) {
    let left = budget / 2;
    (left, budget - left)
}

fn assemble_truncated_output(prefix: &str, suffix: &str, marker: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + marker.len() + suffix.len() + 1);
    out.push_str(prefix);
    out.push_str(marker);
    out.push_str(suffix);
    out
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod token_counter_tests {
    use super::*;
    use pretty_assertions::assert_eq;

    /// Each byte is one token, like digits in a tabular dump.
    struct ByteCounter;

    impl TokenCounter for ByteCounter {
        fn token_end_offsets(&self, text: &str) -> Vec<usize> {
            text.char_indices().map(|(start, c)| start + c.len_utf8()).collect()
        }
    }

    fn kept(s: &str, plan: &TextTruncation) -> usize {
        s[..plan.removed.start].chars().count() + s[plan.removed.end..].chars().count()
    }

    #[test]
    fn counted_plan_keeps_exactly_the_budget_in_tokens() {
        let s = "1234567890".repeat(100);
        let plan = plan_counted_truncation(&ByteCounter, &s, 100).expect("truncates");
        assert_eq!(kept(&s, &plan), 100);
        assert_eq!(plan.marker, "…900 tokens truncated…");
    }

    #[test]
    fn counted_plan_leaves_fitting_text_alone() {
        assert!(plan_counted_truncation(&ByteCounter, "12345", 5).is_none());
    }

    #[test]
    fn counted_plan_uses_end_windows_for_long_text_on_char_boundaries() {
        let s = "đơn hàng ".repeat(100_000);
        let plan = plan_counted_truncation(&ByteCounter, &s, 11).expect("truncates");
        assert_eq!(kept(&s, &plan), 11);
        assert!(s.is_char_boundary(plan.removed.start) && s.is_char_boundary(plan.removed.end));
    }

    #[test]
    fn four_byte_estimate_undercounts_digits_fourfold() {
        let s = "1234567890".repeat(100);
        assert!(plan_token_truncation(&s, 250).is_none());
        assert!(plan_counted_truncation(&ByteCounter, &s, 250).is_some());
    }
}
