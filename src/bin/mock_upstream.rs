use std::{convert::Infallible, env, error::Error, net::SocketAddr, sync::Arc, time::Duration};

use axum::{
    Router,
    body::{Body, Bytes},
    extract::State,
    http::{Response, StatusCode, header::CONTENT_TYPE},
    routing::{get, post},
};
use futures_util::stream;
use serde_json::json;
use tokio::{net::TcpListener, time::sleep};
use tracing::info;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let config = Arc::new(MockConfig::from_env()?);
    let listener = TcpListener::bind(config.bind_addr).await?;
    let app = Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(config.clone());

    info!(
        label = %config.label,
        address = %config.bind_addr,
        first_token_delay_ms = config.first_token_delay.as_millis(),
        inter_token_delay_ms = config.inter_token_delay.as_millis(),
        "mock OpenAI upstream listening"
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn chat_completions(State(config): State<Arc<MockConfig>>) -> Response<Body> {
    let stream_config = config.clone();
    let stream = stream::unfold(0, move |index| {
        let config = stream_config.clone();
        async move {
            let token_count = config.tokens.len();
            let (delay, event) = match index {
                0 => (
                    Duration::ZERO,
                    chat_event(
                        &config.label,
                        json!({"role": "assistant", "content": ""}),
                        None,
                    ),
                ),
                index if index <= token_count => {
                    let delay = if index == 1 {
                        config.first_token_delay
                    } else {
                        config.inter_token_delay
                    };
                    (
                        delay,
                        chat_event(
                            &config.label,
                            json!({"content": config.tokens[index - 1]}),
                            None,
                        ),
                    )
                }
                index if index == token_count + 1 => (
                    Duration::ZERO,
                    chat_event(&config.label, json!({}), Some("stop")),
                ),
                index if index == token_count + 2 => {
                    (Duration::ZERO, Bytes::from_static(b"data: [DONE]\n\n"))
                }
                _ => return None,
            };

            sleep(delay).await;
            Some((Ok::<_, Infallible>(event), index + 1))
        }
    });

    Response::builder()
        .header(CONTENT_TYPE, "text/event-stream")
        .header("cache-control", "no-cache")
        .header("x-mock-backend", &config.label)
        .body(Body::from_stream(stream))
        .expect("static mock response headers are valid")
}

fn chat_event(label: &str, delta: serde_json::Value, finish_reason: Option<&str>) -> Bytes {
    let event = json!({
        "id": format!("chatcmpl-{label}"),
        "object": "chat.completion.chunk",
        "model": "demo-model",
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    });
    Bytes::from(format!("data: {event}\n\n"))
}

struct MockConfig {
    bind_addr: SocketAddr,
    label: String,
    first_token_delay: Duration,
    inter_token_delay: Duration,
    tokens: Vec<&'static str>,
}

impl MockConfig {
    fn from_env() -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            bind_addr: env::var("MOCK_BIND_ADDR")
                .unwrap_or_else(|_| "127.0.0.1:8000".to_owned())
                .parse()?,
            label: env::var("MOCK_LABEL").unwrap_or_else(|_| "mock".to_owned()),
            first_token_delay: Duration::from_millis(env_u64("MOCK_FIRST_TOKEN_DELAY_MS", 200)?),
            inter_token_delay: Duration::from_millis(env_u64("MOCK_INTER_TOKEN_DELAY_MS", 25)?),
            tokens: vec![
                "Speculative",
                " decoding",
                " validates",
                " draft",
                " tokens",
                " in",
                " parallel.",
            ],
        })
    }
}

fn env_u64(key: &str, default: u64) -> Result<u64, Box<dyn Error>> {
    Ok(env::var(key)
        .unwrap_or_else(|_| default.to_string())
        .parse()?)
}

async fn shutdown_signal() {
    if let Err(error) = tokio::signal::ctrl_c().await {
        tracing::error!(%error, "failed to install shutdown signal handler");
    }
}
