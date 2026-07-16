use std::{collections::HashMap, env, net::SocketAddr, str::FromStr, time::Duration};

use reqwest::Url;
use thiserror::Error;

use crate::RouteMode;

const BIND_ADDR: &str = "SPEC_PROXY_BIND_ADDR";
const BASELINE_URL: &str = "SPEC_PROXY_BASELINE_URL";
const SPECULATIVE_URL: &str = "SPEC_PROXY_SPECULATIVE_URL";
const DEFAULT_MODE: &str = "SPEC_PROXY_DEFAULT_MODE";
const CONNECT_TIMEOUT_MS: &str = "SPEC_PROXY_CONNECT_TIMEOUT_MS";
const REQUEST_TIMEOUT_SECS: &str = "SPEC_PROXY_REQUEST_TIMEOUT_SECS";
const HEALTH_TIMEOUT_MS: &str = "SPEC_PROXY_HEALTH_TIMEOUT_MS";

#[derive(Clone, Debug)]
pub struct Config {
    pub bind_addr: SocketAddr,
    pub baseline_url: Option<Url>,
    pub speculative_url: Url,
    pub default_mode: RouteMode,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
    pub health_timeout: Duration,
}

impl Config {
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_map(env::vars().collect())
    }

    fn from_map(values: HashMap<String, String>) -> Result<Self, ConfigError> {
        let bind_addr = parse_or_default(&values, BIND_ADDR, "0.0.0.0:3000")?;
        let speculative_url = required_url(&values, SPECULATIVE_URL)?;
        let baseline_url = values
            .get(BASELINE_URL)
            .map(|value| parse_url(BASELINE_URL, value))
            .transpose()?;
        let default_mode = parse_or_default(&values, DEFAULT_MODE, "speculative")?;

        if default_mode == RouteMode::Baseline && baseline_url.is_none() {
            return Err(ConfigError::MissingBaselineForDefault);
        }

        let connect_timeout_ms = parse_positive_or_default(&values, CONNECT_TIMEOUT_MS, 2_000_u64)?;
        let request_timeout_secs =
            parse_positive_or_default(&values, REQUEST_TIMEOUT_SECS, 300_u64)?;
        let health_timeout_ms = parse_positive_or_default(&values, HEALTH_TIMEOUT_MS, 1_000_u64)?;

        Ok(Self {
            bind_addr,
            baseline_url,
            speculative_url,
            default_mode,
            connect_timeout: Duration::from_millis(connect_timeout_ms),
            request_timeout: Duration::from_secs(request_timeout_secs),
            health_timeout: Duration::from_millis(health_timeout_ms),
        })
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ConfigError {
    #[error("required environment variable {0} is not set")]
    Missing(&'static str),
    #[error("{key} has invalid value {value:?}: {reason}")]
    Invalid {
        key: &'static str,
        value: String,
        reason: String,
    },
    #[error("SPEC_PROXY_DEFAULT_MODE=baseline requires SPEC_PROXY_BASELINE_URL")]
    MissingBaselineForDefault,
}

fn required_url(values: &HashMap<String, String>, key: &'static str) -> Result<Url, ConfigError> {
    let value = values.get(key).ok_or(ConfigError::Missing(key))?;
    parse_url(key, value)
}

fn parse_url(key: &'static str, value: &str) -> Result<Url, ConfigError> {
    let mut url = Url::parse(value).map_err(|error| ConfigError::Invalid {
        key,
        value: value.to_owned(),
        reason: error.to_string(),
    })?;

    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err(ConfigError::Invalid {
            key,
            value: value.to_owned(),
            reason: "expected an absolute http(s) URL".to_owned(),
        });
    }

    if !url.path().ends_with('/') {
        let path = format!("{}/", url.path());
        url.set_path(&path);
    }

    Ok(url)
}

fn parse_or_default<T>(
    values: &HashMap<String, String>,
    key: &'static str,
    default: &str,
) -> Result<T, ConfigError>
where
    T: FromStr,
    T::Err: std::fmt::Display,
{
    let value = values.get(key).map(String::as_str).unwrap_or(default);
    value.parse().map_err(|error: T::Err| ConfigError::Invalid {
        key,
        value: value.to_owned(),
        reason: error.to_string(),
    })
}

fn parse_positive_or_default<T>(
    values: &HashMap<String, String>,
    key: &'static str,
    default: T,
) -> Result<T, ConfigError>
where
    T: FromStr + PartialOrd + Default + Copy + std::fmt::Display,
    T::Err: std::fmt::Display,
{
    let value = values
        .get(key)
        .map(String::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| default.to_string());
    let parsed = value
        .parse()
        .map_err(|error: T::Err| ConfigError::Invalid {
            key,
            value: value.clone(),
            reason: error.to_string(),
        })?;

    if parsed <= T::default() {
        return Err(ConfigError::Invalid {
            key,
            value,
            reason: "must be greater than zero".to_owned(),
        });
    }

    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn required_values() -> HashMap<String, String> {
        HashMap::from([(
            SPECULATIVE_URL.to_owned(),
            "http://speculative:8000".to_owned(),
        )])
    }

    #[test]
    fn applies_safe_defaults_and_normalizes_url() {
        let config = Config::from_map(required_values()).unwrap();

        assert_eq!(config.bind_addr, "0.0.0.0:3000".parse().unwrap());
        assert_eq!(config.speculative_url.as_str(), "http://speculative:8000/");
        assert_eq!(config.default_mode, RouteMode::Speculative);
        assert_eq!(config.connect_timeout, Duration::from_secs(2));
        assert_eq!(config.request_timeout, Duration::from_secs(300));
        assert_eq!(config.health_timeout, Duration::from_secs(1));
    }

    #[test]
    fn rejects_baseline_default_without_baseline_url() {
        let mut values = required_values();
        values.insert(DEFAULT_MODE.to_owned(), "baseline".to_owned());

        assert_eq!(
            Config::from_map(values).unwrap_err(),
            ConfigError::MissingBaselineForDefault
        );
    }

    #[test]
    fn rejects_non_http_upstream_url() {
        let values = HashMap::from([(SPECULATIVE_URL.to_owned(), "file:///tmp/model".to_owned())]);

        assert!(matches!(
            Config::from_map(values),
            Err(ConfigError::Invalid {
                key: SPECULATIVE_URL,
                ..
            })
        ));
    }

    #[test]
    fn rejects_zero_timeout() {
        let mut values = required_values();
        values.insert(REQUEST_TIMEOUT_SECS.to_owned(), "0".to_owned());

        assert!(matches!(
            Config::from_map(values),
            Err(ConfigError::Invalid {
                key: REQUEST_TIMEOUT_SECS,
                ..
            })
        ));
    }
}
