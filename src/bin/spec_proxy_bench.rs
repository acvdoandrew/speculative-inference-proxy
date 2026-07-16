use std::{
    collections::{BTreeMap, HashSet},
    env,
    error::Error,
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use futures_util::StreamExt;
use reqwest::{Client, Url, header::AUTHORIZATION};
use serde::{Deserialize, Serialize};
use serde_json::json;
use speculative_inference_proxy::sse::SseObserver;
use tokio::time::Instant;

const SCHEMA_VERSION: u8 = 1;
const SCHEDULE_VERSION: u8 = 1;
const DEFAULT_RUN_ID: &str = "speculation-autopsy-01";

const HELP: &str = r#"Compare baseline and speculative streaming latency through the proxy.

Usage: spec-proxy-bench [OPTIONS]

Options:
  --url <URL>           Proxy base URL [default: http://127.0.0.1:3000]
  --requests <COUNT>    Measured paired rounds per prompt [default: 20]
  --warmup <COUNT>      Warm-up paired rounds across the corpus [default: 2]
  --model <MODEL>       Model sent in the request [default: demo-model]
  --prompt <TEXT>       Single prompt for the ad hoc workflow
  --prompts <PATH>      Validated JSONL prompt corpus (mutually exclusive with --prompt)
  --max-tokens <COUNT>  Fallback maximum for corpus records without max_tokens [default: 64]
  --seed <SEED>         Reproducible schedule and request seed [default: 42]
  --run-id <ID>         Identifier stored in every raw record
  --jsonl <PATH>        Atomically write every measured request as JSONL
  --json                Emit the aggregate summary as JSON
  -h, --help            Print help

Set BENCH_API_KEY to send an Authorization: Bearer header. Its value is never printed or stored.
"#;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let Some(args) = Args::parse_from(env::args().skip(1))? else {
        print!("{HELP}");
        return Ok(());
    };
    let prompts = load_prompts(&args)?;
    let client = Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?;
    let endpoint = args.url.join("/v1/chat/completions")?;
    let api_key = env::var("BENCH_API_KEY").ok();

    let records = run_benchmark(&client, &endpoint, &args, &prompts, api_key.as_deref()).await;
    if let Some(path) = &args.jsonl {
        write_jsonl_atomic(path, &records)?;
    }

    let report = Report::new(&args.run_id, args.seed, &records);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        report.print_table();
    }
    Ok(())
}

async fn run_benchmark(
    client: &Client,
    endpoint: &Url,
    args: &Args,
    prompts: &[Prompt],
    api_key: Option<&str>,
) -> Vec<RawRecord> {
    let mut warmup_rng = DeterministicRng::new(args.seed ^ 0x7761_726d_7570_0001);
    let mut warmup_failures = 0;
    if args.warmup > 0 {
        eprintln!("running {} paired warm-up rounds", args.warmup);
    }
    for _ in 0..args.warmup {
        let prompt = &prompts[warmup_rng.index(prompts.len())];
        for mode in mode_order(warmup_rng.next_u64() & 1 == 0) {
            let attempt = run_once(client, endpoint, args, prompt, mode, api_key).await;
            if attempt.status != "success" {
                warmup_failures += 1;
            }
        }
    }
    if warmup_failures > 0 {
        eprintln!("warm-up completed with {warmup_failures} failed requests");
    }

    let schedule = measurement_schedule(prompts.len(), args.requests, args.seed);
    let mut records = Vec::with_capacity(schedule.len() * 2);
    let progress_interval = (schedule.len() / 20).max(1);
    for (sequence, scheduled) in schedule.iter().enumerate() {
        let prompt = &prompts[scheduled.prompt_index];
        for (order, mode) in mode_order(scheduled.baseline_first).into_iter().enumerate() {
            let attempt = run_once(client, endpoint, args, prompt, mode, api_key).await;
            records.push(RawRecord::new(
                &args.run_id,
                args.seed,
                sequence,
                prompt,
                prompt.max_tokens.unwrap_or(args.max_tokens),
                scheduled.round,
                order as u8,
                mode,
                attempt,
            ));
        }
        let completed = sequence + 1;
        if completed % progress_interval == 0 || completed == schedule.len() {
            eprintln!("measured {completed}/{} paired rounds", schedule.len());
        }
    }
    records
}

async fn run_once(
    client: &Client,
    endpoint: &Url,
    args: &Args,
    prompt: &Prompt,
    mode: Mode,
    api_key: Option<&str>,
) -> Attempt {
    let max_tokens = prompt.max_tokens.unwrap_or(args.max_tokens);
    let payload = json!({
        "model": args.model,
        "messages": [{"role": "user", "content": prompt.prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": args.seed,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    let started_at = Instant::now();
    let mut request = client
        .post(endpoint.clone())
        .header("x-speculation-mode", mode.as_str())
        .json(&payload);
    if let Some(api_key) = api_key {
        request = request.header(AUTHORIZATION, format!("Bearer {api_key}"));
    }

    let response = match request.send().await {
        Ok(response) => response,
        Err(error) => {
            let error_kind = if error.is_timeout() {
                "timeout"
            } else if error.is_connect() {
                "connect"
            } else {
                "request"
            };
            return Attempt::failure(
                "request_error",
                error_kind,
                None,
                None,
                None,
                None,
                started_at.elapsed().as_secs_f64() * 1_000.0,
                None,
                None,
            );
        }
    };

    let time_to_headers_ms = started_at.elapsed().as_secs_f64() * 1_000.0;
    let http_status = response.status().as_u16();
    if !response.status().is_success() {
        return Attempt::failure(
            "http_error",
            "http_status",
            Some(http_status),
            Some(time_to_headers_ms),
            None,
            None,
            started_at.elapsed().as_secs_f64() * 1_000.0,
            None,
            None,
        );
    }

    let mut stream = response.bytes_stream();
    let mut observer = SseObserver::default();
    let mut time_to_first_byte_ms = None;
    let mut time_to_first_output_delta_ms = None;
    while let Some(chunk) = stream.next().await {
        let chunk = match chunk {
            Ok(chunk) => chunk,
            Err(error) => {
                let error_kind = if error.is_timeout() {
                    "timeout"
                } else if error.is_body() {
                    "upstream_reset"
                } else if error.is_decode() {
                    "decode"
                } else {
                    "stream"
                };
                return Attempt::failure(
                    "stream_error",
                    error_kind,
                    Some(http_status),
                    Some(time_to_headers_ms),
                    time_to_first_byte_ms,
                    time_to_first_output_delta_ms,
                    started_at.elapsed().as_secs_f64() * 1_000.0,
                    observer.completion_tokens(),
                    Some(observer.output_chars()),
                );
            }
        };
        if !chunk.is_empty() && time_to_first_byte_ms.is_none() {
            time_to_first_byte_ms = Some(started_at.elapsed().as_secs_f64() * 1_000.0);
        }
        let first_output_delta = observer.observe(&chunk);
        if time_to_first_output_delta_ms.is_none() && first_output_delta {
            time_to_first_output_delta_ms = Some(started_at.elapsed().as_secs_f64() * 1_000.0);
        }
    }

    let total_ms = started_at.elapsed().as_secs_f64() * 1_000.0;
    let output_chars = Some(observer.output_chars());
    let completion_tokens = observer.completion_tokens();
    let Some(time_to_first_byte_ms) = time_to_first_byte_ms else {
        return Attempt::failure(
            "empty_body",
            "empty_body",
            Some(http_status),
            Some(time_to_headers_ms),
            None,
            None,
            total_ms,
            completion_tokens,
            output_chars,
        );
    };
    let Some(time_to_first_output_delta_ms) = time_to_first_output_delta_ms else {
        return Attempt::failure(
            "no_output_delta",
            "unrecognized_or_empty_stream",
            Some(http_status),
            Some(time_to_headers_ms),
            Some(time_to_first_byte_ms),
            None,
            total_ms,
            completion_tokens,
            output_chars,
        );
    };

    Attempt {
        status: "success".to_owned(),
        error_kind: None,
        http_status: Some(http_status),
        time_to_headers_ms: Some(time_to_headers_ms),
        time_to_first_byte_ms: Some(time_to_first_byte_ms),
        time_to_first_output_delta_ms: Some(time_to_first_output_delta_ms),
        total_ms,
        completion_tokens,
        output_chars,
    }
}

#[derive(Debug)]
struct Args {
    url: Url,
    requests: usize,
    warmup: usize,
    model: String,
    prompt: String,
    prompts: Option<PathBuf>,
    max_tokens: u64,
    seed: u64,
    run_id: String,
    jsonl: Option<PathBuf>,
    json: bool,
}

impl Args {
    fn parse_from(
        arguments: impl IntoIterator<Item = String>,
    ) -> Result<Option<Self>, Box<dyn Error>> {
        let mut parsed = Self {
            url: Url::parse("http://127.0.0.1:3000")?,
            requests: 20,
            warmup: 2,
            model: "demo-model".to_owned(),
            prompt: "Explain speculative decoding briefly.".to_owned(),
            prompts: None,
            max_tokens: 64,
            seed: 42,
            run_id: DEFAULT_RUN_ID.to_owned(),
            jsonl: None,
            json: false,
        };
        let mut prompt_was_set = false;
        let mut arguments = arguments.into_iter();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "-h" | "--help" => return Ok(None),
                "--json" => parsed.json = true,
                "--url" => parsed.url = next_value(&mut arguments, "--url")?.parse()?,
                "--requests" => {
                    parsed.requests = parse_positive(&next_value(&mut arguments, "--requests")?)?
                }
                "--warmup" => {
                    parsed.warmup = parse_number(&next_value(&mut arguments, "--warmup")?)?
                }
                "--model" => parsed.model = next_value(&mut arguments, "--model")?,
                "--prompt" => {
                    parsed.prompt = next_value(&mut arguments, "--prompt")?;
                    prompt_was_set = true;
                }
                "--prompts" => {
                    parsed.prompts = Some(next_value(&mut arguments, "--prompts")?.into())
                }
                "--max-tokens" => {
                    parsed.max_tokens =
                        parse_positive(&next_value(&mut arguments, "--max-tokens")?)?
                }
                "--seed" => parsed.seed = parse_number(&next_value(&mut arguments, "--seed")?)?,
                "--run-id" => parsed.run_id = next_value(&mut arguments, "--run-id")?,
                "--jsonl" => parsed.jsonl = Some(next_value(&mut arguments, "--jsonl")?.into()),
                _ => return Err(invalid_input(format!("unknown argument {argument:?}")).into()),
            }
        }

        if !matches!(parsed.url.scheme(), "http" | "https") || parsed.url.host_str().is_none() {
            return Err(invalid_input("--url must be an absolute http(s) URL").into());
        }
        if prompt_was_set && parsed.prompts.is_some() {
            return Err(invalid_input("--prompt and --prompts are mutually exclusive").into());
        }
        if parsed.prompt.trim().is_empty() {
            return Err(invalid_input("--prompt must not be empty").into());
        }
        if parsed.run_id.trim().is_empty() {
            return Err(invalid_input("--run-id must not be empty").into());
        }
        Ok(Some(parsed))
    }
}

fn next_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, io::Error> {
    args.next()
        .ok_or_else(|| invalid_input(format!("{flag} requires a value")))
}

fn parse_number<T>(value: &str) -> Result<T, io::Error>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    value
        .parse::<T>()
        .map_err(|error| invalid_input(format!("invalid value {value:?}: {error}")))
}

fn parse_positive<T>(value: &str) -> Result<T, io::Error>
where
    T: std::str::FromStr + PartialOrd + Default,
    T::Err: std::fmt::Display,
{
    let parsed = parse_number::<T>(value)?;
    if parsed <= T::default() {
        return Err(invalid_input("value must be greater than zero"));
    }
    Ok(parsed)
}

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[derive(Clone, Debug, Deserialize)]
struct Prompt {
    id: String,
    category: String,
    prompt: String,
    #[serde(default)]
    max_tokens: Option<u64>,
}

fn load_prompts(args: &Args) -> Result<Vec<Prompt>, Box<dyn Error>> {
    match &args.prompts {
        Some(path) => {
            let contents = fs::read_to_string(path)?;
            parse_prompt_jsonl(&contents, &path.display().to_string()).map_err(Into::into)
        }
        None => Ok(vec![Prompt {
            id: "single-prompt".to_owned(),
            category: "adhoc".to_owned(),
            prompt: args.prompt.clone(),
            max_tokens: None,
        }]),
    }
}

fn parse_prompt_jsonl(contents: &str, source: &str) -> Result<Vec<Prompt>, io::Error> {
    let mut prompts = Vec::new();
    let mut ids = HashSet::new();
    for (index, line) in contents.lines().enumerate() {
        let line_number = index + 1;
        if line.trim().is_empty() {
            return Err(invalid_input(format!(
                "{source}:{line_number}: empty JSONL line"
            )));
        }
        let prompt: Prompt = serde_json::from_str(line).map_err(|error| {
            invalid_input(format!("{source}:{line_number}: invalid JSON: {error}"))
        })?;
        if prompt.id.trim().is_empty() {
            return Err(invalid_input(format!(
                "{source}:{line_number}: id must not be empty"
            )));
        }
        if prompt.category.trim().is_empty() {
            return Err(invalid_input(format!(
                "{source}:{line_number}: category must not be empty"
            )));
        }
        if prompt.prompt.trim().is_empty() {
            return Err(invalid_input(format!(
                "{source}:{line_number}: prompt must not be empty"
            )));
        }
        if prompt.max_tokens == Some(0) {
            return Err(invalid_input(format!(
                "{source}:{line_number}: max_tokens must be greater than zero"
            )));
        }
        if !ids.insert(prompt.id.clone()) {
            return Err(invalid_input(format!(
                "{source}:{line_number}: duplicate id {:?}",
                prompt.id
            )));
        }
        prompts.push(prompt);
    }
    if prompts.is_empty() {
        return Err(invalid_input(format!(
            "{source}: prompt corpus must contain at least one record"
        )));
    }
    Ok(prompts)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

fn mode_order(baseline_first: bool) -> [Mode; 2] {
    if baseline_first {
        [Mode::Baseline, Mode::Speculative]
    } else {
        [Mode::Speculative, Mode::Baseline]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScheduledPair {
    prompt_index: usize,
    round: usize,
    baseline_first: bool,
}

fn measurement_schedule(prompt_count: usize, requests: usize, seed: u64) -> Vec<ScheduledPair> {
    let mut jobs = Vec::with_capacity(prompt_count * requests);
    for prompt_index in 0..prompt_count {
        for round in 0..requests {
            jobs.push((prompt_index, round));
        }
    }

    let mut schedule_rng = DeterministicRng::new(seed ^ 0x7363_6865_6475_6c65);
    schedule_rng.shuffle(&mut jobs);
    let mut order_rng = DeterministicRng::new(seed ^ 0x6f72_6465_7200_0001);
    jobs.into_iter()
        .map(|(prompt_index, round)| ScheduledPair {
            prompt_index,
            round,
            baseline_first: order_rng.next_u64() & 1 == 0,
        })
        .collect()
}

struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn index(&mut self, length: usize) -> usize {
        (self.next_u64() % length as u64) as usize
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for index in (1..values.len()).rev() {
            let replacement = self.index(index + 1);
            values.swap(index, replacement);
        }
    }
}

struct Attempt {
    status: String,
    error_kind: Option<String>,
    http_status: Option<u16>,
    time_to_headers_ms: Option<f64>,
    time_to_first_byte_ms: Option<f64>,
    time_to_first_output_delta_ms: Option<f64>,
    total_ms: f64,
    completion_tokens: Option<u64>,
    output_chars: Option<usize>,
}

impl Attempt {
    #[allow(clippy::too_many_arguments)]
    fn failure(
        status: &str,
        error_kind: &str,
        http_status: Option<u16>,
        time_to_headers_ms: Option<f64>,
        time_to_first_byte_ms: Option<f64>,
        time_to_first_output_delta_ms: Option<f64>,
        total_ms: f64,
        completion_tokens: Option<u64>,
        output_chars: Option<usize>,
    ) -> Self {
        Self {
            status: status.to_owned(),
            error_kind: Some(error_kind.to_owned()),
            http_status,
            time_to_headers_ms,
            time_to_first_byte_ms,
            time_to_first_output_delta_ms,
            total_ms,
            completion_tokens,
            output_chars,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
struct RawRecord {
    schema_version: u8,
    schedule_version: u8,
    run_id: String,
    seed: u64,
    sequence: usize,
    prompt_id: String,
    category: String,
    requested_max_tokens: u64,
    round: usize,
    order: u8,
    mode: String,
    status: String,
    error_kind: Option<String>,
    http_status: Option<u16>,
    time_to_headers_ms: Option<f64>,
    time_to_first_byte_ms: Option<f64>,
    time_to_first_output_delta_ms: Option<f64>,
    total_ms: f64,
    completion_tokens: Option<u64>,
    output_chars: Option<usize>,
}

impl RawRecord {
    #[allow(clippy::too_many_arguments)]
    fn new(
        run_id: &str,
        seed: u64,
        sequence: usize,
        prompt: &Prompt,
        requested_max_tokens: u64,
        round: usize,
        order: u8,
        mode: Mode,
        attempt: Attempt,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            schedule_version: SCHEDULE_VERSION,
            run_id: run_id.to_owned(),
            seed,
            sequence,
            prompt_id: prompt.id.clone(),
            category: prompt.category.clone(),
            requested_max_tokens,
            round,
            order,
            mode: mode.as_str().to_owned(),
            status: attempt.status,
            error_kind: attempt.error_kind,
            http_status: attempt.http_status,
            time_to_headers_ms: attempt.time_to_headers_ms,
            time_to_first_byte_ms: attempt.time_to_first_byte_ms,
            time_to_first_output_delta_ms: attempt.time_to_first_output_delta_ms,
            total_ms: attempt.total_ms,
            completion_tokens: attempt.completion_tokens,
            output_chars: attempt.output_chars,
        }
    }
}

fn write_jsonl_atomic(path: &Path, records: &[RawRecord]) -> io::Result<()> {
    let file_name = path
        .file_name()
        .ok_or_else(|| invalid_input("--jsonl must name a file"))?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let temporary = parent.join(format!(
        ".{}.tmp-{}",
        file_name.to_string_lossy(),
        std::process::id()
    ));

    let write_result = (|| -> io::Result<()> {
        let file = File::create(&temporary)?;
        let mut writer = BufWriter::new(file);
        for record in records {
            serde_json::to_writer(&mut writer, record).map_err(io::Error::other)?;
            writer.write_all(b"\n")?;
        }
        writer.flush()?;
        writer.get_ref().sync_all()
    })();
    if let Err(error) = write_result {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    if let Err(error) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    Ok(())
}

#[derive(Serialize)]
struct Report {
    schema_version: u8,
    run_id: String,
    seed: u64,
    successful_pairs: usize,
    results: Vec<ModeSummary>,
    ratio_of_marginal_medians: Option<f64>,
    marginal_median_reduction_percent: Option<f64>,
}

impl Report {
    fn new(run_id: &str, seed: u64, records: &[RawRecord]) -> Self {
        let baseline = ModeSummary::new("baseline", records);
        let speculative = ModeSummary::new("speculative", records);
        let baseline_median = baseline
            .time_to_first_output_delta_ms
            .as_ref()
            .map(|distribution| distribution.p50);
        let speculative_median = speculative
            .time_to_first_output_delta_ms
            .as_ref()
            .map(|distribution| distribution.p50);
        let ratio_of_marginal_medians = baseline_median
            .zip(speculative_median)
            .filter(|(_, speculative)| *speculative > 0.0)
            .map(|(baseline, speculative)| baseline / speculative);
        let marginal_median_reduction_percent = baseline_median
            .zip(speculative_median)
            .filter(|(baseline, _)| *baseline > 0.0)
            .map(|(baseline, speculative)| (1.0 - speculative / baseline) * 100.0);

        let mut successful_by_sequence = BTreeMap::new();
        for record in records.iter().filter(|record| record.status == "success") {
            *successful_by_sequence
                .entry(record.sequence)
                .or_insert(0_u8) += 1;
        }

        Self {
            schema_version: SCHEMA_VERSION,
            run_id: run_id.to_owned(),
            seed,
            successful_pairs: successful_by_sequence
                .values()
                .filter(|count| **count == 2)
                .count(),
            results: vec![baseline, speculative],
            ratio_of_marginal_medians,
            marginal_median_reduction_percent,
        }
    }

    fn print_table(&self) {
        println!(
            "{:<13} {:>5} {:>5} {:>5} {:>14} {:>14} {:>14}",
            "mode", "n", "ok", "fail", "headers p50", "first delta p50", "first delta p95"
        );
        for result in &self.results {
            println!(
                "{:<13} {:>5} {:>5} {:>5} {:>14} {:>14} {:>14}",
                result.mode,
                result.samples,
                result.successes,
                result.failures,
                format_milliseconds(result.time_to_headers_ms.as_ref().map(|value| value.p50)),
                format_milliseconds(
                    result
                        .time_to_first_output_delta_ms
                        .as_ref()
                        .map(|value| value.p50)
                ),
                format_milliseconds(
                    result
                        .time_to_first_output_delta_ms
                        .as_ref()
                        .map(|value| value.p95)
                ),
            );
        }
        println!();
        println!("successful paired rounds: {}", self.successful_pairs);
        match self.ratio_of_marginal_medians {
            Some(ratio) => println!("ratio of marginal first-delta medians: {ratio:.2}x"),
            None => println!("ratio of marginal first-delta medians: unavailable"),
        }
        match self.marginal_median_reduction_percent {
            Some(change) => println!("marginal median first-delta reduction: {change:.1}%"),
            None => println!("marginal median first-delta reduction: unavailable"),
        }
    }
}

fn format_milliseconds(value: Option<f64>) -> String {
    value.map_or_else(|| "—".to_owned(), |value| format!("{value:.1} ms"))
}

#[derive(Serialize)]
struct ModeSummary {
    mode: &'static str,
    samples: usize,
    successes: usize,
    failures: usize,
    failure_counts: BTreeMap<String, usize>,
    time_to_headers_ms: Option<Distribution>,
    time_to_first_byte_ms: Option<Distribution>,
    time_to_first_output_delta_ms: Option<Distribution>,
    total_ms: Option<Distribution>,
    completion_tokens: Option<Distribution>,
    output_chars: Option<Distribution>,
}

impl ModeSummary {
    fn new(mode: &'static str, records: &[RawRecord]) -> Self {
        let mode_records: Vec<_> = records
            .iter()
            .filter(|record| record.mode == mode)
            .collect();
        let successful: Vec<_> = mode_records
            .iter()
            .copied()
            .filter(|record| record.status == "success")
            .collect();
        let mut failure_counts = BTreeMap::new();
        for record in mode_records
            .iter()
            .copied()
            .filter(|record| record.status != "success")
        {
            *failure_counts.entry(record.status.clone()).or_insert(0) += 1;
        }

        Self {
            mode,
            samples: mode_records.len(),
            successes: successful.len(),
            failures: mode_records.len() - successful.len(),
            failure_counts,
            time_to_headers_ms: Distribution::new(
                successful
                    .iter()
                    .filter_map(|record| record.time_to_headers_ms),
            ),
            time_to_first_byte_ms: Distribution::new(
                successful
                    .iter()
                    .filter_map(|record| record.time_to_first_byte_ms),
            ),
            time_to_first_output_delta_ms: Distribution::new(
                successful
                    .iter()
                    .filter_map(|record| record.time_to_first_output_delta_ms),
            ),
            total_ms: Distribution::new(successful.iter().map(|record| record.total_ms)),
            completion_tokens: Distribution::new(
                successful
                    .iter()
                    .filter_map(|record| record.completion_tokens.map(|value| value as f64)),
            ),
            output_chars: Distribution::new(
                successful
                    .iter()
                    .filter_map(|record| record.output_chars.map(|value| value as f64)),
            ),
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
    fn new(values: impl Iterator<Item = f64>) -> Option<Self> {
        let mut values: Vec<_> = values.collect();
        if values.is_empty() {
            return None;
        }
        values.sort_by(f64::total_cmp);
        Some(Self {
            mean: values.iter().sum::<f64>() / values.len() as f64,
            p50: percentile(&values, 0.50),
            p95: percentile(&values, 0.95),
        })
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

    fn prompt() -> Prompt {
        Prompt {
            id: "test-prompt".to_owned(),
            category: "test".to_owned(),
            prompt: "Say hello.".to_owned(),
            max_tokens: None,
        }
    }

    fn successful_attempt(first_delta_ms: f64) -> Attempt {
        Attempt {
            status: "success".to_owned(),
            error_kind: None,
            http_status: Some(200),
            time_to_headers_ms: Some(1.0),
            time_to_first_byte_ms: Some(2.0),
            time_to_first_output_delta_ms: Some(first_delta_ms),
            total_ms: 10.0,
            completion_tokens: Some(4),
            output_chars: Some(12),
        }
    }

    #[test]
    fn nearest_rank_percentiles_are_deterministic() {
        let values = [1.0, 2.0, 3.0, 4.0, 100.0];
        assert_eq!(percentile(&values, 0.50), 3.0);
        assert_eq!(percentile(&values, 0.95), 100.0);
    }

    #[test]
    fn schedule_and_treatment_order_are_seeded() {
        let first = measurement_schedule(4, 3, 42);
        let repeated = measurement_schedule(4, 3, 42);
        let different = measurement_schedule(4, 3, 43);
        assert_eq!(first, repeated);
        assert_ne!(first, different);
        assert_eq!(first.len(), 12);
    }

    #[test]
    fn validates_prompt_records_before_running() {
        let prompts = parse_prompt_jsonl(
            "{\"id\":\"one\",\"category\":\"short\",\"prompt\":\"Hello\",\"future\":true}\n",
            "fixture.jsonl",
        )
        .unwrap();
        assert_eq!(prompts.len(), 1);

        let duplicate = "{\"id\":\"one\",\"category\":\"short\",\"prompt\":\"Hello\"}\n{\"id\":\"one\",\"category\":\"short\",\"prompt\":\"Again\"}\n";
        assert!(parse_prompt_jsonl(duplicate, "fixture.jsonl").is_err());
        assert!(parse_prompt_jsonl("\n", "fixture.jsonl").is_err());
    }

    #[test]
    fn failed_samples_remain_in_report() {
        let prompt = prompt();
        let records = vec![
            RawRecord::new(
                "run",
                42,
                0,
                &prompt,
                64,
                0,
                0,
                Mode::Baseline,
                successful_attempt(100.0),
            ),
            RawRecord::new(
                "run",
                42,
                0,
                &prompt,
                64,
                0,
                1,
                Mode::Speculative,
                Attempt::failure(
                    "stream_error",
                    "upstream_reset",
                    Some(200),
                    Some(1.0),
                    Some(2.0),
                    Some(80.0),
                    90.0,
                    None,
                    Some(3),
                ),
            ),
        ];

        let report = Report::new("run", 42, &records);
        assert_eq!(report.successful_pairs, 0);
        assert_eq!(report.results[0].successes, 1);
        assert_eq!(report.results[1].failures, 1);
        assert_eq!(report.results[1].failure_counts["stream_error"], 1);
    }
}
