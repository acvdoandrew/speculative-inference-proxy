use serde_json::Value;

const MAX_PENDING_LINE_BYTES: usize = 64 * 1024;

#[derive(Default)]
pub(crate) struct TokenObserver {
    pending: Vec<u8>,
    observed: bool,
}

impl TokenObserver {
    pub(crate) fn observe(&mut self, chunk: &[u8]) -> bool {
        if self.observed {
            return false;
        }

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

            if serde_json::from_slice(data).is_ok_and(|event| contains_generated_output(&event)) {
                self.observed = true;
                self.pending.clear();
                return true;
            }
        }

        if self.pending.len() > MAX_PENDING_LINE_BYTES {
            self.pending.clear();
        }
        false
    }
}

fn contains_generated_output(event: &Value) -> bool {
    let choice_output = event
        .get("choices")
        .and_then(Value::as_array)
        .is_some_and(|choices| choices.iter().any(choice_contains_output));
    if choice_output {
        return true;
    }

    matches!(
        event.get("type").and_then(Value::as_str),
        Some(
            "response.output_text.delta"
                | "response.reasoning_text.delta"
                | "response.refusal.delta"
                | "response.function_call_arguments.delta"
        )
    ) && event.get("delta").is_some_and(non_empty_text)
}

fn choice_contains_output(choice: &Value) -> bool {
    if choice.get("text").is_some_and(non_empty_text) {
        return true;
    }

    let Some(delta) = choice.get("delta") else {
        return false;
    };
    if ["content", "reasoning_content", "refusal"]
        .iter()
        .any(|field| delta.get(*field).is_some_and(non_empty_text))
    {
        return true;
    }

    if delta
        .get("function_call")
        .is_some_and(function_contains_output)
    {
        return true;
    }

    delta
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| {
            calls
                .iter()
                .any(|call| call.get("function").is_some_and(function_contains_output))
        })
}

fn function_contains_output(function: &Value) -> bool {
    ["name", "arguments"]
        .iter()
        .any(|field| function.get(*field).is_some_and(non_empty_text))
}

fn non_empty_text(value: &Value) -> bool {
    match value {
        Value::String(text) => !text.is_empty(),
        Value::Array(parts) => parts.iter().any(|part| {
            part.get("text").is_some_and(non_empty_text)
                || part.get("content").is_some_and(non_empty_text)
        }),
        _ => false,
    }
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
        let mut observer = TokenObserver::default();
        assert!(!observer.observe(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n"
        ));
        assert!(!observer.observe(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel"));
        assert!(observer.observe(b"lo\"}}]}\n\n"));
        assert!(
            !observer.observe(b"data: {\"choices\":[{\"delta\":{\"content\":\"again\"}}]}\n\n")
        );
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
            let mut observer = TokenObserver::default();
            assert!(observer.observe(event));
        }
    }

    #[test]
    fn ignores_comments_malformed_events_and_done_marker() {
        let mut observer = TokenObserver::default();
        assert!(!observer.observe(b": keepalive\n\n"));
        assert!(!observer.observe(b"data: not-json\n\n"));
        assert!(!observer.observe(b"data: [DONE]\n\n"));
    }

    #[test]
    fn bounds_unterminated_input() {
        let mut observer = TokenObserver::default();
        assert!(!observer.observe(&vec![b'x'; MAX_PENDING_LINE_BYTES + 1]));
        assert!(observer.pending.is_empty());
    }
}
