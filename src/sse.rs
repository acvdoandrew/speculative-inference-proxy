use serde_json::Value;

const MAX_PENDING_LINE_BYTES: usize = 64 * 1024;

#[derive(Default)]
pub struct SseObserver {
    pending: Vec<u8>,
    observed_output: bool,
    output_chars: usize,
    completion_tokens: Option<u64>,
}

impl SseObserver {
    pub fn observe(&mut self, chunk: &[u8]) -> bool {
        let mut first_output_delta = false;
        self.pending.extend_from_slice(chunk);
        while let Some(newline) = self.pending.iter().position(|byte| *byte == b'\n') {
            let mut line: Vec<_> = self.pending.drain(..=newline).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }

            let Some(data) = line.strip_prefix(b"data:") else {
                continue;
            };
            let data = trim_ascii_whitespace(data);
            if data == b"[DONE]" {
                continue;
            }

            let Ok(event) = serde_json::from_slice::<Value>(data) else {
                continue;
            };
            if let Some(completion_tokens) = completion_tokens(&event) {
                self.completion_tokens = Some(completion_tokens);
            }
            let output_chars = generated_output_chars(&event);
            self.output_chars = self.output_chars.saturating_add(output_chars);
            if output_chars > 0 && !self.observed_output {
                self.observed_output = true;
                first_output_delta = true;
            }
        }

        if self.pending.len() > MAX_PENDING_LINE_BYTES {
            self.pending.clear();
        }
        first_output_delta
    }

    pub const fn output_chars(&self) -> usize {
        self.output_chars
    }

    pub const fn completion_tokens(&self) -> Option<u64> {
        self.completion_tokens
    }
}

pub type TokenObserver = SseObserver;

fn generated_output_chars(event: &Value) -> usize {
    let choice_output_chars = event
        .get("choices")
        .and_then(Value::as_array)
        .map(|choices| choices.iter().map(choice_output_chars).sum())
        .unwrap_or_default();
    if choice_output_chars > 0 {
        return choice_output_chars;
    }

    if matches!(
        event.get("type").and_then(Value::as_str),
        Some(
            "response.output_text.delta"
                | "response.reasoning_text.delta"
                | "response.refusal.delta"
                | "response.function_call_arguments.delta"
        )
    ) {
        return event.get("delta").map(text_chars).unwrap_or_default();
    }
    0
}

fn choice_output_chars(choice: &Value) -> usize {
    let direct_text_chars = choice.get("text").map(text_chars).unwrap_or_default();

    let Some(delta) = choice.get("delta") else {
        return direct_text_chars;
    };
    let delta_text_chars: usize = ["content", "reasoning_content", "refusal"]
        .iter()
        .map(|field| delta.get(*field).map(text_chars).unwrap_or_default())
        .sum();

    let function_chars = delta
        .get("function_call")
        .map(function_output_chars)
        .unwrap_or_default();

    let tool_call_chars: usize = delta
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .filter_map(|call| call.get("function"))
                .map(function_output_chars)
                .sum()
        })
        .unwrap_or_default();

    direct_text_chars + delta_text_chars + function_chars + tool_call_chars
}

fn function_output_chars(function: &Value) -> usize {
    ["name", "arguments"]
        .iter()
        .map(|field| function.get(*field).map(text_chars).unwrap_or_default())
        .sum()
}

fn text_chars(value: &Value) -> usize {
    match value {
        Value::String(text) => text.chars().count(),
        Value::Array(parts) => parts
            .iter()
            .map(|part| match part {
                Value::String(_) | Value::Array(_) => text_chars(part),
                _ => {
                    part.get("text").map(text_chars).unwrap_or_default()
                        + part.get("content").map(text_chars).unwrap_or_default()
                }
            })
            .sum(),
        _ => 0,
    }
}

fn completion_tokens(event: &Value) -> Option<u64> {
    event
        .get("usage")
        .and_then(|usage| usage.get("completion_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| {
            event
                .get("response")
                .and_then(|response| response.get("usage"))
                .and_then(|usage| usage.get("output_tokens"))
                .and_then(Value::as_u64)
        })
}

fn trim_ascii_whitespace(mut input: &[u8]) -> &[u8] {
    while input.first().is_some_and(u8::is_ascii_whitespace) {
        input = &input[1..];
    }
    while input.last().is_some_and(u8::is_ascii_whitespace) {
        input = &input[..input.len() - 1];
    }
    input
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_role_chunk_and_finds_split_chat_token() {
        let mut observer = SseObserver::default();
        assert!(!observer.observe(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n"
        ));
        assert!(!observer.observe(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel"));
        assert!(observer.observe(b"lo\"}}]}\n\n"));
        assert!(
            !observer.observe(b"data: {\"choices\":[{\"delta\":{\"content\":\"again\"}}]}\n\n")
        );
        assert!(
            !observer.observe(b"data: {\"choices\":[],\"usage\":{\"completion_tokens\":2}}\n\n")
        );
        assert_eq!(observer.output_chars(), 10);
        assert_eq!(observer.completion_tokens(), Some(2));
    }

    #[test]
    fn recognizes_completion_responses_and_reasoning_tokens() {
        let cases: &[&[u8]] = &[
            b"data: {\"choices\":[{\"text\":\" token\"}]}\n\n",
            b"event: response.output_text.delta\r\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"token\"}\r\n\r\n",
            b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"{\"}}]}}]}\n\n",
        ];

        for event in cases {
            let mut observer = SseObserver::default();
            assert!(observer.observe(event));
            assert!(observer.output_chars() > 0);
        }
    }

    #[test]
    fn ignores_comments_malformed_events_and_done_marker() {
        let mut observer = SseObserver::default();
        assert!(!observer.observe(b": keepalive\n\n"));
        assert!(!observer.observe(b"data: not-json\n\n"));
        assert!(!observer.observe(b"data: [DONE]\n\n"));
    }

    #[test]
    fn bounds_unterminated_input() {
        let mut observer = SseObserver::default();
        assert!(!observer.observe(&vec![b'x'; MAX_PENDING_LINE_BYTES + 1]));
        assert!(observer.pending.is_empty());
    }

    #[test]
    fn captures_final_usage_without_treating_it_as_output() {
        let mut observer = SseObserver::default();
        assert!(
            !observer.observe(b"data: {\"choices\":[],\"usage\":{\"completion_tokens\":17}}\n\n")
        );
        assert_eq!(observer.completion_tokens(), Some(17));
        assert_eq!(observer.output_chars(), 0);
    }
}
