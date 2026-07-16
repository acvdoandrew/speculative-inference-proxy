use std::{
    collections::HashSet,
    pin::Pin,
    str::FromStr,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::State,
    http::{
        HeaderMap, HeaderName, HeaderValue, Request, Response, StatusCode, Uri,
        header::{CONNECTION, CONTENT_TYPE, HOST},
    },
    response::{IntoResponse, Response as AxumResponse},
    routing::{any, get},
};
use futures_util::Stream;
use reqwest::{Client, Url};
use serde::Serialize;
use thiserror::Error;
use tracing::{debug, warn};

use crate::{
    config::Config,
    metrics::{Metrics, RequestMetrics, StreamTerminationReason},
    sse::TokenObserver,
};

pub const ROUTE_HEADER: &str = "x-speculation-mode";

const HOP_BY_HOP_HEADERS: [&str; 9] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "proxy-connection",
];

#[derive(Clone)]
pub struct AppState {
    inner: Arc<InnerState>,
}

struct InnerState {
    client: Client,
    baseline_url: Option<Url>,
    speculative_url: Url,
    default_mode: RouteMode,
    health_timeout: Duration,
    metrics: Metrics,
}

impl AppState {
    pub fn from_config(config: &Config) -> Result<Self, reqwest::Error> {
        let client = Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout)
            .build()?;

        Ok(Self::new_with_health_timeout(
            client,
            config.baseline_url.clone(),
            config.speculative_url.clone(),
            config.default_mode,
            config.health_timeout,
        ))
    }

    pub fn new(
        client: Client,
        baseline_url: Option<Url>,
        speculative_url: Url,
        default_mode: RouteMode,
    ) -> Self {
        Self::new_with_health_timeout(
            client,
            baseline_url,
            speculative_url,
            default_mode,
            Duration::from_secs(1),
        )
    }

    fn new_with_health_timeout(
        client: Client,
        baseline_url: Option<Url>,
        speculative_url: Url,
        default_mode: RouteMode,
        health_timeout: Duration,
    ) -> Self {
        Self {
            inner: Arc::new(InnerState {
                client,
                baseline_url,
                speculative_url,
                default_mode,
                health_timeout,
                metrics: Metrics::new(),
            }),
        }
    }

    fn upstream(&self, mode: RouteMode) -> Result<&Url, ProxyError> {
        match mode {
            RouteMode::Baseline => self
                .inner
                .baseline_url
                .as_ref()
                .ok_or(ProxyError::BaselineUnavailable),
            RouteMode::Speculative => Ok(&self.inner.speculative_url),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteMode {
    Baseline,
    #[default]
    Speculative,
}

impl RouteMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Speculative => "speculative",
        }
    }
}

impl FromStr for RouteMode {
    type Err = RouteModeParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "baseline" => Ok(Self::Baseline),
            "speculative" => Ok(Self::Speculative),
            _ => Err(RouteModeParseError),
        }
    }
}

#[derive(Debug, Error)]
#[error("expected baseline or speculative")]
pub struct RouteModeParseError;

pub fn app(state: AppState) -> Router {
    Router::new()
        .route("/health/live", get(liveness))
        .route("/health/ready", get(readiness))
        .route("/metrics", get(metrics))
        .route("/v1", any(proxy_request))
        .route("/v1/{*path}", any(proxy_request))
        .with_state(state)
}

async fn liveness() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn readiness(State(state): State<AppState>) -> (StatusCode, Json<ReadinessResponse>) {
    let speculative_check = probe_upstream(
        &state.inner.client,
        &state.inner.speculative_url,
        state.inner.health_timeout,
    );
    let baseline_check = async {
        match &state.inner.baseline_url {
            Some(url) => {
                Some(probe_upstream(&state.inner.client, url, state.inner.health_timeout).await)
            }
            None => None,
        }
    };
    let (speculative_ready, baseline_ready) = tokio::join!(speculative_check, baseline_check);

    let default_ready = match state.inner.default_mode {
        RouteMode::Baseline => baseline_ready.unwrap_or(false),
        RouteMode::Speculative => speculative_ready,
    };
    let all_configured_ready = speculative_ready && baseline_ready.unwrap_or(true);
    let status = if !default_ready {
        "unavailable"
    } else if all_configured_ready {
        "ok"
    } else {
        "degraded"
    };
    let status_code = if default_ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };

    (
        status_code,
        Json(ReadinessResponse {
            status,
            default_mode: state.inner.default_mode.as_str(),
            upstreams: UpstreamHealth {
                speculative: readiness_label(speculative_ready),
                baseline: baseline_ready.map(readiness_label),
            },
        }),
    )
}

async fn probe_upstream(client: &Client, base_url: &Url, timeout: Duration) -> bool {
    let Ok(url) = base_url.join("health") else {
        return false;
    };

    client
        .get(url)
        .timeout(timeout)
        .send()
        .await
        .is_ok_and(|response| response.status().is_success())
}

const fn readiness_label(ready: bool) -> &'static str {
    if ready { "up" } else { "down" }
}

async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    (
        [(
            CONTENT_TYPE,
            "application/openmetrics-text; version=1.0.0; charset=utf-8",
        )],
        state.inner.metrics.render(),
    )
}

async fn proxy_request(
    State(state): State<AppState>,
    request: Request<Body>,
) -> Result<Response<Body>, ProxyError> {
    let mode = requested_mode(request.headers(), state.inner.default_mode)?;
    let request_metrics = state.inner.metrics.begin(mode);
    let upstream = match state.upstream(mode) {
        Ok(upstream) => upstream,
        Err(error) => {
            request_metrics.observe_response(error.status_code());
            return Err(error);
        }
    };
    let target_url = match upstream_url(upstream, request.uri()) {
        Ok(url) => url,
        Err(error) => {
            request_metrics.observe_response(error.status_code());
            return Err(error);
        }
    };
    let (parts, body) = request.into_parts();

    debug!(
        %mode,
        method = %parts.method,
        path = %parts.uri.path(),
        "forwarding request"
    );

    let request_headers = end_to_end_headers(&parts.headers, &[ROUTE_HEADER]);
    let upstream_response = match state
        .inner
        .client
        .request(parts.method, target_url)
        .headers(request_headers)
        .body(reqwest::Body::wrap_stream(body.into_data_stream()))
        .send()
        .await
    {
        Ok(response) => response,
        Err(error) => {
            request_metrics.observe_upstream_error(&error);
            let error = ProxyError::Upstream(error);
            request_metrics.observe_response(error.status_code());
            return Err(error);
        }
    };

    let status = upstream_response.status();
    request_metrics.observe_upstream_headers(status);
    let token_observer = is_event_stream(upstream_response.headers()).then(TokenObserver::default);
    let mut headers = end_to_end_headers(upstream_response.headers(), &[]);
    headers.insert(
        HeaderName::from_static(ROUTE_HEADER),
        HeaderValue::from_static(mode.as_str()),
    );
    let response_stream = InstrumentedResponseStream::new(
        upstream_response.bytes_stream(),
        request_metrics,
        token_observer,
        mode,
    );
    let response_body = Body::from_stream(response_stream);

    let mut response = Response::new(response_body);
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    Ok(response)
}

fn is_event_stream(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|media_type| media_type.trim().eq_ignore_ascii_case("text/event-stream"))
}

fn requested_mode(headers: &HeaderMap, default: RouteMode) -> Result<RouteMode, ProxyError> {
    let Some(value) = headers.get(ROUTE_HEADER) else {
        return Ok(default);
    };
    let value = value
        .to_str()
        .map_err(|_| ProxyError::InvalidMode("header is not valid ASCII".to_owned()))?;
    value
        .parse()
        .map_err(|error: RouteModeParseError| ProxyError::InvalidMode(error.to_string()))
}

fn upstream_url(base: &Url, uri: &Uri) -> Result<Url, ProxyError> {
    let relative_path = uri.path().trim_start_matches('/');
    let mut url = base
        .join(relative_path)
        .map_err(|error| ProxyError::InvalidTarget(error.to_string()))?;
    url.set_query(uri.query());
    Ok(url)
}

fn end_to_end_headers(headers: &HeaderMap, additionally_removed: &[&str]) -> HeaderMap {
    let mut connection_headers = HashSet::new();
    for value in headers.get_all(CONNECTION).iter() {
        let Ok(value) = value.to_str() else {
            continue;
        };
        connection_headers.extend(
            value
                .split(',')
                .filter_map(|name| HeaderName::from_bytes(name.trim().as_bytes()).ok()),
        );
    }

    let mut filtered = HeaderMap::with_capacity(headers.len());
    for (name, value) in headers.iter().filter(|(name, _)| {
        *name != HOST
            && !HOP_BY_HOP_HEADERS.contains(&name.as_str())
            && !connection_headers.contains(*name)
            && !additionally_removed.contains(&name.as_str())
    }) {
        filtered.append(name.clone(), value.clone());
    }
    filtered
}

struct InstrumentedResponseStream<S> {
    inner: Pin<Box<S>>,
    request_metrics: RequestMetrics,
    token_observer: Option<TokenObserver>,
    mode: RouteMode,
    terminated: bool,
}

impl<S> InstrumentedResponseStream<S> {
    fn new(
        inner: S,
        request_metrics: RequestMetrics,
        token_observer: Option<TokenObserver>,
        mode: RouteMode,
    ) -> Self {
        Self {
            inner: Box::pin(inner),
            request_metrics,
            token_observer,
            mode,
            terminated: false,
        }
    }

    fn observe_termination(&mut self, reason: StreamTerminationReason) {
        if self.terminated {
            return;
        }
        self.terminated = true;
        self.request_metrics.observe_stream_termination(reason);
    }
}

impl<S> Stream for InstrumentedResponseStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>>,
{
    type Item = Result<Bytes, reqwest::Error>;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.inner.as_mut().poll_next(context) {
            Poll::Ready(Some(Ok(bytes))) => {
                if !bytes.is_empty() {
                    this.request_metrics.observe_first_byte();
                }
                if this
                    .token_observer
                    .as_mut()
                    .is_some_and(|observer| observer.observe(&bytes))
                {
                    this.request_metrics.observe_first_output_delta();
                }
                Poll::Ready(Some(Ok(bytes)))
            }
            Poll::Ready(Some(Err(error))) => {
                this.observe_termination(StreamTerminationReason::UpstreamError);
                warn!(mode = %this.mode, "upstream response stream failed after headers");
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                this.observe_termination(StreamTerminationReason::Complete);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

#[derive(Debug, Error)]
enum ProxyError {
    #[error("invalid {ROUTE_HEADER} header: {0}")]
    InvalidMode(String),
    #[error("the baseline upstream is not configured")]
    BaselineUnavailable,
    #[error("could not construct the upstream URL: {0}")]
    InvalidTarget(String),
    #[error("upstream request failed: {0}")]
    Upstream(reqwest::Error),
}

impl IntoResponse for ProxyError {
    fn into_response(self) -> AxumResponse {
        let (status, code, message) = match &self {
            Self::InvalidMode(_) => (
                StatusCode::BAD_REQUEST,
                "invalid_route_mode",
                self.to_string(),
            ),
            Self::BaselineUnavailable => (
                StatusCode::SERVICE_UNAVAILABLE,
                "baseline_unavailable",
                self.to_string(),
            ),
            Self::InvalidTarget(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "proxy_configuration_error",
                "the proxy could not construct the upstream request".to_owned(),
            ),
            Self::Upstream(error) if error.is_timeout() => (
                StatusCode::GATEWAY_TIMEOUT,
                "upstream_timeout",
                "the upstream did not respond before the configured timeout".to_owned(),
            ),
            Self::Upstream(_) => (
                StatusCode::BAD_GATEWAY,
                "upstream_unavailable",
                "the proxy could not reach the selected upstream".to_owned(),
            ),
        };

        warn!(%status, error = %self, "proxy request failed");
        (
            status,
            Json(ErrorEnvelope {
                error: ErrorBody {
                    code,
                    message: &message,
                    kind: "proxy_error",
                },
            }),
        )
            .into_response()
    }
}

impl ProxyError {
    fn status_code(&self) -> StatusCode {
        match self {
            Self::InvalidMode(_) => StatusCode::BAD_REQUEST,
            Self::BaselineUnavailable => StatusCode::SERVICE_UNAVAILABLE,
            Self::InvalidTarget(_) => StatusCode::INTERNAL_SERVER_ERROR,
            Self::Upstream(error) if error.is_timeout() => StatusCode::GATEWAY_TIMEOUT,
            Self::Upstream(_) => StatusCode::BAD_GATEWAY,
        }
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Serialize)]
struct ReadinessResponse {
    status: &'static str,
    default_mode: &'static str,
    upstreams: UpstreamHealth,
}

#[derive(Serialize)]
struct UpstreamHealth {
    speculative: &'static str,
    baseline: Option<&'static str>,
}

#[derive(Serialize)]
struct ErrorEnvelope<'a> {
    error: ErrorBody<'a>,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    code: &'static str,
    message: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
}

impl std::fmt::Display for RouteMode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use std::{convert::Infallible, io, time::Duration};

    use super::*;
    use axum::{
        body::{Bytes, to_bytes},
        http::{
            Method,
            header::{CONTENT_TYPE, SET_COOKIE},
        },
    };
    use futures_util::{StreamExt, stream};
    use serde_json::{Value, json};
    use tokio::net::TcpListener;
    use tokio::time::{sleep, timeout};
    use tower::ServiceExt;

    async fn spawn_upstream(label: &'static str) -> Url {
        async fn handler(
            State(label): State<&'static str>,
            request: Request<Body>,
        ) -> impl IntoResponse {
            let method = request.method().clone();
            let uri = request.uri().clone();
            let headers = request.headers().clone();
            let body = to_bytes(request.into_body(), usize::MAX).await.unwrap();
            let body = if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice::<Value>(&body).unwrap()
            };

            Json(json!({
                "label": label,
                "method": method.as_str(),
                "path": uri.path(),
                "query": uri.query(),
                "authorization": headers
                    .get("authorization")
                    .and_then(|value| value.to_str().ok()),
                "route_header_forwarded": headers.contains_key(ROUTE_HEADER),
                "connection_header_forwarded": headers.contains_key("x-remove-me"),
                "body": body,
            }))
        }

        let app = Router::new().fallback(any(handler)).with_state(label);
        spawn_app(app, "/api/").await
    }

    async fn spawn_app(app: Router, base_path: &str) -> Url {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Url::parse(&format!("http://{address}{base_path}")).unwrap()
    }

    async fn closed_upstream_url() -> Url {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        Url::parse(&format!("http://{address}/")).unwrap()
    }

    async fn test_app(default_mode: RouteMode, with_baseline: bool) -> Router {
        let speculative_url = spawn_upstream("speculative").await;
        let baseline_url = if with_baseline {
            Some(spawn_upstream("baseline").await)
        } else {
            None
        };
        let state = AppState::new(Client::new(), baseline_url, speculative_url, default_mode);
        app(state)
    }

    #[tokio::test]
    async fn defaults_to_speculative_and_forwards_request() {
        let response = test_app(RouteMode::Speculative, true)
            .await
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions?trace=true")
                    .header(CONTENT_TYPE, "application/json")
                    .header("authorization", "Bearer secret")
                    .header(CONNECTION, "x-remove-me")
                    .header("x-remove-me", "private")
                    .body(Body::from(r#"{"model":"demo"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[ROUTE_HEADER], "speculative");
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["label"], "speculative");
        assert_eq!(value["method"], "POST");
        assert_eq!(value["path"], "/api/v1/chat/completions");
        assert_eq!(value["query"], "trace=true");
        assert_eq!(value["authorization"], "Bearer secret");
        assert_eq!(value["route_header_forwarded"], false);
        assert_eq!(value["connection_header_forwarded"], false);
        assert_eq!(value["body"]["model"], "demo");
    }

    #[tokio::test]
    async fn filters_every_connection_value_and_preserves_repeated_end_to_end_headers() {
        async fn header_handler(request: Request<Body>) -> Response<Body> {
            let headers = request.headers();
            let body = json!({
                "remove_one_forwarded": headers.contains_key("x-remove-one"),
                "remove_two_forwarded": headers.contains_key("x-remove-two"),
                "repeated_request_values": headers
                    .get_all("x-repeat-request")
                    .iter()
                    .filter_map(|value| value.to_str().ok())
                    .collect::<Vec<_>>(),
            });
            let mut response = Response::new(Body::from(serde_json::to_vec(&body).unwrap()));
            response
                .headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
            response
                .headers_mut()
                .append(CONNECTION, HeaderValue::from_static("x-upstream-one"));
            response
                .headers_mut()
                .append(CONNECTION, HeaderValue::from_static("x-upstream-two"));
            response
                .headers_mut()
                .insert("x-upstream-one", HeaderValue::from_static("private"));
            response
                .headers_mut()
                .insert("x-upstream-two", HeaderValue::from_static("private"));
            response
                .headers_mut()
                .append(SET_COOKIE, HeaderValue::from_static("first=1"));
            response
                .headers_mut()
                .append(SET_COOKIE, HeaderValue::from_static("second=2"));
            response
        }

        let upstream = Router::new().fallback(any(header_handler));
        let upstream_url = spawn_app(upstream, "/").await;
        let proxy = app(AppState::new(
            Client::new(),
            None,
            upstream_url,
            RouteMode::Speculative,
        ));
        let mut request = Request::builder()
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        request
            .headers_mut()
            .append(CONNECTION, HeaderValue::from_static("x-remove-one"));
        request
            .headers_mut()
            .append(CONNECTION, HeaderValue::from_static("x-remove-two"));
        request
            .headers_mut()
            .insert("x-remove-one", HeaderValue::from_static("private"));
        request
            .headers_mut()
            .insert("x-remove-two", HeaderValue::from_static("private"));
        request
            .headers_mut()
            .append("x-repeat-request", HeaderValue::from_static("first"));
        request
            .headers_mut()
            .append("x-repeat-request", HeaderValue::from_static("second"));

        let response = proxy.oneshot(request).await.unwrap();

        assert!(!response.headers().contains_key(CONNECTION));
        assert!(!response.headers().contains_key("x-upstream-one"));
        assert!(!response.headers().contains_key("x-upstream-two"));
        let cookies = response
            .headers()
            .get_all(SET_COOKIE)
            .iter()
            .map(|value| value.to_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(cookies, ["first=1", "second=2"]);

        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["remove_one_forwarded"], false);
        assert_eq!(value["remove_two_forwarded"], false);
        assert_eq!(value["repeated_request_values"], json!(["first", "second"]));
    }

    #[tokio::test]
    async fn explicit_header_selects_baseline() {
        let response = test_app(RouteMode::Speculative, true)
            .await
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(ROUTE_HEADER, "baseline")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[ROUTE_HEADER], "baseline");
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["label"], "baseline");
    }

    #[tokio::test]
    async fn unavailable_baseline_returns_openai_shaped_error() {
        let response = test_app(RouteMode::Speculative, false)
            .await
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(ROUTE_HEADER, "baseline")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["code"], "baseline_unavailable");
        assert_eq!(value["error"]["type"], "proxy_error");
    }

    #[tokio::test]
    async fn invalid_mode_returns_bad_request() {
        let response = test_app(RouteMode::Speculative, true)
            .await
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(ROUTE_HEADER, "fastest")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn liveness_does_not_depend_on_upstream() {
        let response = test_app(RouteMode::Speculative, false)
            .await
            .oneshot(
                Request::builder()
                    .uri("/health/live")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn streams_response_before_upstream_finishes() {
        async fn streaming_handler() -> Response<Body> {
            let chunks = stream::unfold(0, |index| async move {
                match index {
                    0 => Some((
                        Ok::<_, Infallible>(Bytes::from_static(
                            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
                        )),
                        1,
                    )),
                    1 => {
                        sleep(Duration::from_secs(1)).await;
                        Some((
                            Ok::<_, Infallible>(Bytes::from_static(
                                b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
                            )),
                            2,
                        ))
                    }
                    _ => None,
                }
            });
            Response::builder()
                .header(CONTENT_TYPE, "text/event-stream")
                .body(Body::from_stream(chunks))
                .unwrap()
        }

        let upstream = Router::new().route("/v1/chat/completions", any(streaming_handler));
        let upstream_url = spawn_app(upstream, "/").await;
        let proxy = app(AppState::new(
            Client::new(),
            None,
            upstream_url,
            RouteMode::Speculative,
        ));

        let response = timeout(
            Duration::from_millis(500),
            proxy.clone().oneshot(
                Request::builder()
                    .uri("/v1/chat/completions")
                    .body(Body::empty())
                    .unwrap(),
            ),
        )
        .await
        .expect("proxy buffered the full upstream response")
        .unwrap();

        assert_eq!(response.headers()[CONTENT_TYPE], "text/event-stream");
        let mut body = response.into_body().into_data_stream();
        let first = timeout(Duration::from_millis(500), body.next())
            .await
            .expect("first SSE event was buffered")
            .unwrap()
            .unwrap();
        assert_eq!(
            first,
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n"
        );

        let second = timeout(Duration::from_secs(2), body.next())
            .await
            .expect("second SSE event never arrived")
            .unwrap()
            .unwrap();
        assert_eq!(
            second,
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n"
        );
        assert!(
            timeout(Duration::from_millis(500), body.next())
                .await
                .expect("completed SSE stream did not terminate")
                .is_none()
        );
        drop(body);

        let metrics = proxy
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let metrics = to_bytes(metrics.into_body(), usize::MAX).await.unwrap();
        let metrics = String::from_utf8(metrics.to_vec()).unwrap();
        assert!(metrics.contains(
            "spec_proxy_time_to_first_output_delta_seconds_count{mode=\"speculative\"} 1"
        ));
        assert!(metrics.contains(
            "spec_proxy_stream_terminations_total{mode=\"speculative\",reason=\"complete\"} 1"
        ));
    }

    #[tokio::test]
    async fn records_upstream_stream_errors_after_headers() {
        async fn failing_stream_handler() -> Response<Body> {
            let chunks = stream::unfold(0, |index| async move {
                match index {
                    0 => Some((
                        Ok::<_, io::Error>(Bytes::from_static(
                            b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
                        )),
                        1,
                    )),
                    1 => {
                        sleep(Duration::from_millis(20)).await;
                        Some((Err(io::Error::other("fixture stream failure")), 2))
                    }
                    _ => None,
                }
            });
            Response::builder()
                .header(CONTENT_TYPE, "text/event-stream")
                .body(Body::from_stream(chunks))
                .unwrap()
        }

        let upstream = Router::new().route("/v1/chat/completions", any(failing_stream_handler));
        let upstream_url = spawn_app(upstream, "/").await;
        let proxy = app(AppState::new(
            Client::new(),
            None,
            upstream_url,
            RouteMode::Speculative,
        ));

        let response = proxy
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/chat/completions")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        let first = timeout(Duration::from_millis(500), body.next())
            .await
            .expect("first SSE event never arrived")
            .unwrap()
            .unwrap();
        assert_eq!(
            first,
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"
        );
        let error = timeout(Duration::from_millis(500), body.next())
            .await
            .expect("stream error never arrived")
            .expect("stream ended cleanly instead of returning an error");
        assert!(error.is_err());
        drop(body);

        let metrics = proxy
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let metrics = to_bytes(metrics.into_body(), usize::MAX).await.unwrap();
        let metrics = String::from_utf8(metrics.to_vec()).unwrap();
        assert!(metrics.contains(
            "spec_proxy_stream_terminations_total{mode=\"speculative\",reason=\"upstream_error\"} 1"
        ));
        assert!(!metrics.contains(
            "spec_proxy_stream_terminations_total{mode=\"speculative\",reason=\"complete\"}"
        ));
        assert!(metrics.contains("spec_proxy_in_flight_requests{mode=\"speculative\"} 0"));
    }

    #[tokio::test]
    async fn readiness_is_degraded_when_optional_baseline_is_down() {
        let speculative_url = spawn_upstream("speculative").await;
        let baseline_url = closed_upstream_url().await;
        let proxy = app(AppState::new(
            Client::new(),
            Some(baseline_url),
            speculative_url,
            RouteMode::Speculative,
        ));

        let response = proxy
            .oneshot(
                Request::builder()
                    .uri("/health/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["status"], "degraded");
        assert_eq!(value["default_mode"], "speculative");
        assert_eq!(value["upstreams"]["speculative"], "up");
        assert_eq!(value["upstreams"]["baseline"], "down");
    }

    #[tokio::test]
    async fn readiness_fails_when_default_upstream_is_down() {
        let state = AppState::new_with_health_timeout(
            Client::new(),
            None,
            closed_upstream_url().await,
            RouteMode::Speculative,
            Duration::from_millis(100),
        );

        let response = app(state)
            .oneshot(
                Request::builder()
                    .uri("/health/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["status"], "unavailable");
        assert_eq!(value["upstreams"]["speculative"], "down");
        assert_eq!(value["upstreams"]["baseline"], Value::Null);
    }

    #[tokio::test]
    async fn metrics_report_completed_requests_by_mode() {
        let proxy = test_app(RouteMode::Speculative, true).await;
        let response = proxy
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(ROUTE_HEADER, "baseline")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        to_bytes(response.into_body(), usize::MAX).await.unwrap();

        let response = proxy
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            response.headers()[CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("application/openmetrics-text")
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let output = String::from_utf8(body.to_vec()).unwrap();
        assert!(output.contains("spec_proxy_requests_total{mode=\"baseline\"} 1"));
        assert!(output.contains("spec_proxy_responses_total{mode=\"baseline\",status=\"200\"} 1"));
        assert!(
            output.contains("spec_proxy_time_to_first_byte_seconds_count{mode=\"baseline\"} 1")
        );
        assert!(output.contains("spec_proxy_in_flight_requests{mode=\"baseline\"} 0"));
    }
}
