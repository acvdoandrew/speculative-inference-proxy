use std::{env, error::Error, io, time::Duration};

use futures_util::StreamExt;
use reqwest::{Client, Url, header::AUTHORIZATION};
use serde::Serialize;
use serde_json::json;
use speculative_inference_proxy::sse::TokenObserver;
use tokio::time::Instant;

const HELP: &str = r#"Compare baseline and speculative streaming latency through the proxy.

Usage: spec-proxy-bench [OPTIONS]

Options:
  --url <URL>           Proxy base URL [default: http://127.0.0.1:3000]
  --requests <COUNT>    Measured requests per mode [default: 20]
  --warmup <COUNT>      Warm-up requests per mode [default: 2]
  --model <MODEL>       Model sent in the request [default: demo-model]
  --prompt <TEXT>       User prompt [default: Explain speculative decoding briefly.]
  --max-tokens <COUNT>  Maximum generated tokens [default: 64]
  --json                Emit machine-readable JSON
  -h, --help            Print help

Set BENCH_API_KEY to send an Authorization: Bearer header.
"#;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let Some(args) = Args::parse()? else {
        print!("{HELP}");
        return Ok(());
    };

    let client = Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?;
    let endpoint = args.url.join("/v1/chat/completions")?;
    let api_key = env::var("BENCH_API_KEY").ok();

    for round in 0..args.warmup {
        for mode in mode_order(round) {
            run_once(&client, endpoint.clone(), &args, mode, api_key.as_deref()).await?;
        }
    }

    let mut baseline = Vec::with_capacity(args.requests);
    let mut speculative = Vec::with_capacity(args.requests);
    for round in 0..args.requests {
        for mode in mode_order(round) {
            let sample =
                run_once(&client, endpoint.clone(), &args, mode, api_key.as_deref()).await?;
            match mode {
                Mode::Baseline => baseline.push(sample),
                Mode::Speculative => speculative.push(sample),
            }
        }
    }

    let report = Report::new(baseline, speculative);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        report.print_table();
    }
    Ok(())
}

async fn run_once(
    client: &Client,
    endpoint: Url,
    args: &Args,
    mode: Mode,
    api_key: Option<&str>,
) -> Result<Sample, Box<dyn Error>> {
    let payload = json!({
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": true,
    });
    let started_at = Instant::now();
    let mut request = client
        .post(endpoint)
        .header("x-speculation-mode", mode.as_str())
        .json(&payload);
    if let Some(api_key) = api_key {
        request = request.header(AUTHORIZATION, format!("Bearer {api_key}"));
    }

    let response = request.send().await?;
    let time_to_headers_ms = started_at.elapsed().as_secs_f64() * 1_000.0;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(invalid_input(format!(
            "{} request failed with {status}: {}",
            mode.as_str(),
            truncate(&body, 512)
        ))
        .into());
    }

    let mut stream = response.bytes_stream();
    let mut observer = TokenObserver::default();
    let mut time_to_first_byte_ms = None;
    let mut time_to_first_token_ms = None;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if !chunk.is_empty() && time_to_first_byte_ms.is_none() {
            time_to_first_byte_ms = Some(started_at.elapsed().as_secs_f64() * 1_000.0);
        }
        if time_to_first_token_ms.is_none() && observer.observe(&chunk) {
            time_to_first_token_ms = Some(started_at.elapsed().as_secs_f64() * 1_000.0);
        }
    }

    Ok(Sample {
        time_to_headers_ms,
        time_to_first_byte_ms: time_to_first_byte_ms.ok_or_else(|| {
            invalid_input(format!("{} upstream returned an empty body", mode.as_str()))
        })?,
        time_to_first_token_ms: time_to_first_token_ms.ok_or_else(|| {
            invalid_input(format!(
                "{} upstream produced no recognized OpenAI SSE token",
                mode.as_str()
            ))
        })?,
        total_ms: started_at.elapsed().as_secs_f64() * 1_000.0,
    })
}

#[derive(Debug)]
struct Args {
    url: Url,
    requests: usize,
    warmup: usize,
    model: String,
    prompt: String,
    max_tokens: u64,
    json: bool,
}

impl Args {
    fn parse() -> Result<Option<Self>, Box<dyn Error>> {
        let mut parsed = Self {
            url: Url::parse("http://127.0.0.1:3000")?,
            requests: 20,
            warmup: 2,
            model: "demo-model".to_owned(),
            prompt: "Explain speculative decoding briefly.".to_owned(),
            max_tokens: 64,
            json: false,
        };
        let mut args = env::args().skip(1);
        while let Some(argument) = args.next() {
            match argument.as_str() {
                "-h" | "--help" => return Ok(None),
                "--json" => parsed.json = true,
                "--url" => parsed.url = next_value(&mut args, "--url")?.parse()?,
                "--requests" => {
                    parsed.requests = parse_positive(&next_value(&mut args, "--requests")?)?
                }
                "--warmup" => parsed.warmup = next_value(&mut args, "--warmup")?.parse()?,
                "--model" => parsed.model = next_value(&mut args, "--model")?,
                "--prompt" => parsed.prompt = next_value(&mut args, "--prompt")?,
                "--max-tokens" => {
                    parsed.max_tokens = parse_positive(&next_value(&mut args, "--max-tokens")?)?
                }
                _ => return Err(invalid_input(format!("unknown argument {argument:?}")).into()),
            }
        }

        if !matches!(parsed.url.scheme(), "http" | "https") || parsed.url.host_str().is_none() {
            return Err(invalid_input("--url must be an absolute http(s) URL").into());
        }
        Ok(Some(parsed))
    }
}

fn next_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, io::Error> {
    args.next()
        .ok_or_else(|| invalid_input(format!("{flag} requires a value")))
}

fn parse_positive<T>(value: &str) -> Result<T, io::Error>
where
    T: std::str::FromStr + PartialOrd + Default,
    T::Err: std::fmt::Display,
{
    let parsed = value
        .parse::<T>()
        .map_err(|error| invalid_input(format!("invalid value {value:?}: {error}")))?;
    if parsed <= T::default() {
        return Err(invalid_input("value must be greater than zero"));
    }
    Ok(parsed)
}

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn truncate(input: &str, max_chars: usize) -> String {
    let mut chars = input.chars();
    let truncated: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{truncated}…")
    } else {
        truncated
    }
}

fn mode_order(round: usize) -> [Mode; 2] {
    if round % 2 == 0 {
        [Mode::Baseline, Mode::Speculative]
    } else {
        [Mode::Speculative, Mode::Baseline]
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Baseline,
    Speculative,
}

impl Mode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Speculative => "speculative",
        }
    }
}

#[derive(Clone, Copy)]
struct Sample {
    time_to_headers_ms: f64,
    time_to_first_byte_ms: f64,
    time_to_first_token_ms: f64,
    total_ms: f64,
}

#[derive(Serialize)]
struct Report {
    results: Vec<ModeSummary>,
    median_ttft_speedup: f64,
    median_ttft_reduction_percent: f64,
}

impl Report {
    fn new(baseline: Vec<Sample>, speculative: Vec<Sample>) -> Self {
        let baseline = ModeSummary::new("baseline", &baseline);
        let speculative = ModeSummary::new("speculative", &speculative);
        let median_ttft_speedup =
            baseline.time_to_first_token_ms.p50 / speculative.time_to_first_token_ms.p50;
        let median_ttft_reduction_percent = (1.0
            - speculative.time_to_first_token_ms.p50 / baseline.time_to_first_token_ms.p50)
            * 100.0;

        Self {
            results: vec![baseline, speculative],
            median_ttft_speedup,
            median_ttft_reduction_percent,
        }
    }

    fn print_table(&self) {
        println!(
            "{:<13} {:>4} {:>12} {:>12} {:>12} {:>12}",
            "mode", "n", "headers p50", "TTFB p50", "TTFT p50", "TTFT p95"
        );
        for result in &self.results {
            println!(
                "{:<13} {:>4} {:>9.1} ms {:>9.1} ms {:>9.1} ms {:>9.1} ms",
                result.mode,
                result.samples,
                result.time_to_headers_ms.p50,
                result.time_to_first_byte_ms.p50,
                result.time_to_first_token_ms.p50,
                result.time_to_first_token_ms.p95,
            );
        }
        println!();
        println!("median TTFT ratio: {:.2}x", self.median_ttft_speedup);
        println!(
            "median TTFT change: {:.1}%",
            self.median_ttft_reduction_percent
        );
    }
}

#[derive(Serialize)]
struct ModeSummary {
    mode: &'static str,
    samples: usize,
    time_to_headers_ms: Distribution,
    time_to_first_byte_ms: Distribution,
    time_to_first_token_ms: Distribution,
    total_ms: Distribution,
}

impl ModeSummary {
    fn new(mode: &'static str, samples: &[Sample]) -> Self {
        Self {
            mode,
            samples: samples.len(),
            time_to_headers_ms: Distribution::new(
                samples.iter().map(|sample| sample.time_to_headers_ms),
            ),
            time_to_first_byte_ms: Distribution::new(
                samples.iter().map(|sample| sample.time_to_first_byte_ms),
            ),
            time_to_first_token_ms: Distribution::new(
                samples.iter().map(|sample| sample.time_to_first_token_ms),
            ),
            total_ms: Distribution::new(samples.iter().map(|sample| sample.total_ms)),
        }
    }
}

#[derive(Serialize)]
struct Distribution {
    mean: f64,
    p50: f64,
    p95: f64,
}

impl Distribution {
    fn new(values: impl Iterator<Item = f64>) -> Self {
        let mut values: Vec<_> = values.collect();
        values.sort_by(f64::total_cmp);
        Self {
            mean: values.iter().sum::<f64>() / values.len() as f64,
            p50: percentile(&values, 0.50),
            p95: percentile(&values, 0.95),
        }
    }
}

fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    let index = ((sorted.len() as f64 * quantile).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[index]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_percentiles_are_deterministic() {
        let values = [1.0, 2.0, 3.0, 4.0, 100.0];
        assert_eq!(percentile(&values, 0.50), 3.0);
        assert_eq!(percentile(&values, 0.95), 100.0);
    }

    #[test]
    fn truncation_respects_unicode_boundaries() {
        assert_eq!(truncate("éclair", 2), "éc…");
        assert_eq!(truncate("ok", 10), "ok");
    }
}
