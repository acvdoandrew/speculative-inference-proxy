use std::{sync::Arc, time::Instant};

use axum::http::StatusCode;
use prometheus_client::{
    encoding::{EncodeLabelSet, text::encode},
    metrics::{
        counter::Counter,
        family::Family,
        gauge::Gauge,
        histogram::{Histogram, exponential_buckets},
    },
    registry::Registry,
};
use reqwest::Error as ReqwestError;

use crate::RouteMode;

type HistogramFamily = Family<ModeLabels, Histogram, fn() -> Histogram>;

#[derive(Clone)]
pub(crate) struct Metrics {
    inner: Arc<MetricsInner>,
}

struct MetricsInner {
    registry: Registry,
    requests: Family<ModeLabels, Counter>,
    responses: Family<ResponseLabels, Counter>,
    in_flight: Family<ModeLabels, Gauge>,
    upstream_errors: Family<ErrorLabels, Counter>,
    stream_terminations: Family<StreamTerminationLabels, Counter>,
    time_to_headers: HistogramFamily,
    time_to_first_byte: HistogramFamily,
    time_to_first_output_delta: HistogramFamily,
    request_duration: HistogramFamily,
}

impl Metrics {
    pub(crate) fn new() -> Self {
        let requests = Family::default();
        let responses = Family::default();
        let in_flight = Family::default();
        let upstream_errors = Family::default();
        let stream_terminations = Family::default();
        let time_to_headers = histogram_family();
        let time_to_first_byte = histogram_family();
        let time_to_first_output_delta = histogram_family();
        let request_duration = histogram_family();
        let mut registry = Registry::default();

        registry.register(
            "spec_proxy_requests",
            "OpenAI-compatible requests accepted by route mode",
            requests.clone(),
        );
        registry.register(
            "spec_proxy_responses",
            "Proxy responses by route mode and HTTP status",
            responses.clone(),
        );
        registry.register(
            "spec_proxy_in_flight_requests",
            "Requests currently being proxied by route mode",
            in_flight.clone(),
        );
        registry.register(
            "spec_proxy_upstream_errors",
            "Requests that failed before receiving upstream headers",
            upstream_errors.clone(),
        );
        registry.register(
            "spec_proxy_stream_terminations",
            "Observed upstream response stream terminal outcomes after headers",
            stream_terminations.clone(),
        );
        registry.register(
            "spec_proxy_time_to_headers_seconds",
            "Seconds from proxy receipt to upstream response headers",
            time_to_headers.clone(),
        );
        registry.register(
            "spec_proxy_time_to_first_byte_seconds",
            "Seconds from proxy receipt to the first non-empty upstream body chunk",
            time_to_first_byte.clone(),
        );
        registry.register(
            "spec_proxy_time_to_first_output_delta_seconds",
            "Seconds from proxy receipt to the first generated-output OpenAI SSE delta",
            time_to_first_output_delta.clone(),
        );
        registry.register(
            "spec_proxy_request_duration_seconds",
            "Seconds from proxy receipt until the response body completes or disconnects",
            request_duration.clone(),
        );

        Self {
            inner: Arc::new(MetricsInner {
                registry,
                requests,
                responses,
                in_flight,
                upstream_errors,
                stream_terminations,
                time_to_headers,
                time_to_first_byte,
                time_to_first_output_delta,
                request_duration,
            }),
        }
    }

    pub(crate) fn begin(&self, mode: RouteMode) -> RequestMetrics {
        let labels = ModeLabels::new(mode);
        self.inner.requests.get_or_create(&labels).inc();
        self.inner.in_flight.get_or_create(&labels).inc();

        RequestMetrics {
            metrics: self.clone(),
            labels,
            started_at: Instant::now(),
            first_byte_observed: false,
            first_output_delta_observed: false,
        }
    }

    pub(crate) fn render(&self) -> String {
        let mut output = String::new();
        encode(&mut output, &self.inner.registry)
            .expect("encoding metrics into a String cannot fail");
        output
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) struct RequestMetrics {
    metrics: Metrics,
    labels: ModeLabels,
    started_at: Instant,
    first_byte_observed: bool,
    first_output_delta_observed: bool,
}

impl RequestMetrics {
    pub(crate) fn observe_upstream_headers(&self, status: StatusCode) {
        self.observe_response(status);
        self.metrics
            .inner
            .time_to_headers
            .get_or_create(&self.labels)
            .observe(self.started_at.elapsed().as_secs_f64());
    }

    pub(crate) fn observe_response(&self, status: StatusCode) {
        self.metrics
            .inner
            .responses
            .get_or_create(&ResponseLabels::new(self.labels.mode.clone(), status))
            .inc();
    }

    pub(crate) fn observe_first_byte(&mut self) {
        if self.first_byte_observed {
            return;
        }

        self.first_byte_observed = true;
        self.metrics
            .inner
            .time_to_first_byte
            .get_or_create(&self.labels)
            .observe(self.started_at.elapsed().as_secs_f64());
    }

    pub(crate) fn observe_first_output_delta(&mut self) {
        if self.first_output_delta_observed {
            return;
        }

        self.first_output_delta_observed = true;
        self.metrics
            .inner
            .time_to_first_output_delta
            .get_or_create(&self.labels)
            .observe(self.started_at.elapsed().as_secs_f64());
    }

    pub(crate) fn observe_stream_termination(&self, reason: StreamTerminationReason) {
        self.metrics
            .inner
            .stream_terminations
            .get_or_create(&StreamTerminationLabels::new(
                self.labels.mode.clone(),
                reason,
            ))
            .inc();
    }

    pub(crate) fn observe_upstream_error(&self, error: &ReqwestError) {
        let kind = if error.is_timeout() {
            "timeout"
        } else if error.is_connect() {
            "connect"
        } else {
            "request"
        };
        self.metrics
            .inner
            .upstream_errors
            .get_or_create(&ErrorLabels::new(self.labels.mode.clone(), kind))
            .inc();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StreamTerminationReason {
    Complete,
    UpstreamError,
}

impl StreamTerminationReason {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::UpstreamError => "upstream_error",
        }
    }
}

impl Drop for RequestMetrics {
    fn drop(&mut self) {
        self.metrics
            .inner
            .request_duration
            .get_or_create(&self.labels)
            .observe(self.started_at.elapsed().as_secs_f64());
        self.metrics
            .inner
            .in_flight
            .get_or_create(&self.labels)
            .dec();
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct ModeLabels {
    mode: String,
}

impl ModeLabels {
    fn new(mode: RouteMode) -> Self {
        Self {
            mode: mode.as_str().to_owned(),
        }
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct ResponseLabels {
    mode: String,
    status: String,
}

impl ResponseLabels {
    fn new(mode: String, status: StatusCode) -> Self {
        Self {
            mode,
            status: status.as_u16().to_string(),
        }
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct ErrorLabels {
    mode: String,
    kind: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct StreamTerminationLabels {
    mode: String,
    reason: String,
}

impl StreamTerminationLabels {
    fn new(mode: String, reason: StreamTerminationReason) -> Self {
        Self {
            mode,
            reason: reason.as_str().to_owned(),
        }
    }
}

impl ErrorLabels {
    fn new(mode: String, kind: &str) -> Self {
        Self {
            mode,
            kind: kind.to_owned(),
        }
    }
}

fn histogram_family() -> HistogramFamily {
    Family::new_with_constructor(latency_histogram as fn() -> Histogram)
}

fn latency_histogram() -> Histogram {
    Histogram::new(exponential_buckets(0.005, 2.0, 16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_bounded_route_and_status_labels() {
        let metrics = Metrics::new();
        {
            let mut request = metrics.begin(RouteMode::Speculative);
            request.observe_upstream_headers(StatusCode::OK);
            request.observe_first_byte();
            request.observe_first_output_delta();
            request.observe_stream_termination(StreamTerminationReason::Complete);
        }

        let output = metrics.render();
        assert!(output.contains("spec_proxy_requests_total{mode=\"speculative\"} 1"));
        assert!(
            output.contains("spec_proxy_responses_total{mode=\"speculative\",status=\"200\"} 1")
        );
        assert!(output.contains("spec_proxy_in_flight_requests{mode=\"speculative\"} 0"));
        assert!(output.contains(
            "spec_proxy_stream_terminations_total{mode=\"speculative\",reason=\"complete\"} 1"
        ));
        assert!(output.contains("spec_proxy_time_to_first_byte_seconds_count"));
        assert!(output.contains("spec_proxy_time_to_first_output_delta_seconds_count"));
        assert!(output.contains("spec_proxy_request_duration_seconds_count"));
    }
}
