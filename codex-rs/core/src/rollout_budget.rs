use crate::config::RolloutBudgetConfig;
use codex_protocol::ThreadId;
use codex_protocol::error::CodexErr;
use codex_protocol::error::Result as CodexResult;
use codex_protocol::protocol::TokenUsage;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::OnceLock;

/// Budget reminder returned by a controller and acknowledged after history insertion.
pub struct RolloutBudgetReminder {
    pub remaining_tokens: i64,
    /// Backend-defined reminder position, returned unchanged on acknowledgement.
    pub reminder_index: i64,
    /// Replaces the remaining-tokens text once the budget limit has been reached.
    pub finalization_prompt: Option<String>,
}

/// Shared accounting and reminder state for one root-thread session tree.
#[derive(Default)]
pub(crate) struct RolloutBudget {
    state: OnceLock<Mutex<RolloutBudgetState>>,
}

struct RolloutBudgetState {
    config: RolloutBudgetConfig,
    weighted_tokens_used: f64,
    /// Last reminder delivered to each thread, so every thread observes crossed thresholds.
    deliveries: HashMap<ThreadId, ThreadBudgetDelivery>,
}

struct ThreadBudgetDelivery {
    window_id: String,
    reminder_index: i64,
}

impl RolloutBudget {
    pub(crate) fn configure(&self, config: RolloutBudgetConfig) {
        self.state.get_or_init(|| {
            Mutex::new(RolloutBudgetState {
                config,
                weighted_tokens_used: 0.0,
                deliveries: HashMap::new(),
            })
        });
    }

    /// Records usage and returns whether an enforced budget is exhausted.
    pub(crate) fn record_usage(&self, usage: &TokenUsage) -> CodexResult<bool> {
        let Some(mut state) = self.lock() else {
            return Ok(false);
        };
        let units = if let Some(units) = usage.codex_rollout_budget_units.as_ref() {
            let units = units.as_f64().unwrap_or(f64::NAN);
            if !units.is_finite() || units < 0.0 {
                return Err(CodexErr::Fatal(
                    "response.completed usage.codex_rollout_budget_units must be finite and non-negative"
                        .to_string(),
                ));
            }
            units
        } else {
            usage.output_tokens.max(0) as f64 * state.config.sampling_token_weight
                + usage.non_cached_input() as f64 * state.config.prefill_token_weight
        };
        state.weighted_tokens_used += units;
        let enforced_limit = state
            .config
            .limit_tokens
            .saturating_add(state.config.finalization_reserve_tokens);
        Ok(state.config.enforce_limit && state.weighted_tokens_used >= enforced_limit as f64)
    }

    pub(crate) fn pending_reminder(
        &self,
        thread_id: ThreadId,
        window_id: &str,
    ) -> Option<RolloutBudgetReminder> {
        let state = self.lock()?;
        let remaining_tokens = (state.config.limit_tokens as f64 - state.weighted_tokens_used)
            .max(0.0)
            .floor() as i64;
        let finalization_prompt = (remaining_tokens == 0)
            .then(|| state.config.finalization_prompt.clone())
            .flatten();
        let reminder_index = state
            .config
            .reminder_at_remaining_tokens
            .iter()
            .filter(|&&threshold| remaining_tokens <= threshold)
            .count() as i64
            + i64::from(finalization_prompt.is_some());
        if state.deliveries.get(&thread_id).is_some_and(|delivery| {
            delivery.window_id.as_str() == window_id && delivery.reminder_index >= reminder_index
        }) {
            return None;
        }
        Some(RolloutBudgetReminder {
            remaining_tokens,
            reminder_index,
            finalization_prompt,
        })
    }

    pub(crate) fn mark_reminder_delivered(
        &self,
        thread_id: ThreadId,
        window_id: &str,
        reminder: RolloutBudgetReminder,
    ) {
        // Mark delivery only after history insertion; cancellation before then should retry it.
        let Some(mut state) = self.lock() else {
            return;
        };
        state.deliveries.insert(
            thread_id,
            ThreadBudgetDelivery {
                window_id: window_id.to_string(),
                reminder_index: reminder.reminder_index,
            },
        );
    }

    fn lock(&self) -> Option<MutexGuard<'_, RolloutBudgetState>> {
        self.state.get().map(|state| {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pretty_assertions::assert_eq;

    fn budget(reserve: i64) -> RolloutBudget {
        let budget = RolloutBudget::default();
        budget.configure(RolloutBudgetConfig {
            enforce_limit: true,
            limit_tokens: 100,
            reminder_at_remaining_tokens: vec![50],
            sampling_token_weight: 1.0,
            prefill_token_weight: 0.0,
            finalization_prompt: Some("finish now".to_string()),
            finalization_reserve_tokens: reserve,
        });
        budget
    }

    fn output_usage(output_tokens: i64) -> TokenUsage {
        TokenUsage {
            output_tokens,
            ..Default::default()
        }
    }

    #[test]
    fn reserve_defers_enforcement_and_finalization_is_delivered_once() {
        let budget = budget(/*reserve*/ 20);
        let thread_id = ThreadId::new();

        let reminder = budget.pending_reminder(thread_id, "w").expect("first reminder");
        assert_eq!(reminder.finalization_prompt, None);
        budget.mark_reminder_delivered(thread_id, "w", reminder);

        assert_eq!(budget.record_usage(&output_usage(110)).unwrap(), false);
        let reminder = budget.pending_reminder(thread_id, "w").expect("finalization");
        assert_eq!(reminder.finalization_prompt.as_deref(), Some("finish now"));
        budget.mark_reminder_delivered(thread_id, "w", reminder);
        assert!(budget.pending_reminder(thread_id, "w").is_none());

        assert_eq!(budget.record_usage(&output_usage(10)).unwrap(), true);
    }

    #[test]
    fn finalization_is_redelivered_after_compaction_replaces_the_window() {
        let budget = budget(/*reserve*/ 20);
        let thread_id = ThreadId::new();
        budget.record_usage(&output_usage(105)).unwrap();
        let reminder = budget.pending_reminder(thread_id, "w1").expect("finalization");
        budget.mark_reminder_delivered(thread_id, "w1", reminder);

        let reminder = budget.pending_reminder(thread_id, "w2").expect("new window");
        assert_eq!(reminder.finalization_prompt.as_deref(), Some("finish now"));
    }

    #[test]
    fn zero_reserve_keeps_the_original_limit() {
        let budget = budget(/*reserve*/ 0);
        assert_eq!(budget.record_usage(&output_usage(100)).unwrap(), true);
    }
}
