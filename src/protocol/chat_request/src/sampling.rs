//! Sampling options and logprobs: what a request may override, in the C++
//! check order. The server's defaults never reach this module; C++ applies
//! the overrides to them and validates the result.

use crate::error::{Outcome, bad_request};
use gufo_json::Value;

/// A member's value, as far as the checks look at it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Null,
    Bool(bool),
    Number(f64),
    Text,
    /// `texts`: it has items, all of them strings.
    Array {
        texts: bool,
    },
    Object {
        empty: bool,
    },
}

impl From<&Value> for Kind {
    fn from(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(value) => Self::Bool(*value),
            Value::Number(number) => Self::Number(number.value()),
            Value::String(_) => Self::Text,
            Value::Array(items) => Self::Array {
                texts: !items.is_empty()
                    && items.iter().all(|item| matches!(item, Value::String(_))),
            },
            Value::Object(object) => Self::Object { empty: object.is_empty() },
        }
    }
}

/// `GufoChatSampling`: the options a request sets, each with its bit in `set`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GufoChatSampling {
    pub set: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub top_k: i32,
    pub min_keep: u64,
    pub repeat_last_n: u64,
    pub seed: i64,
}

pub const SET_TEMPERATURE: u32 = 1 << 0;
pub const SET_TOP_K: u32 = 1 << 1;
pub const SET_TOP_P: u32 = 1 << 2;
pub const SET_MIN_P: u32 = 1 << 3;
pub const SET_MIN_KEEP: u32 = 1 << 4;
pub const SET_SEED: u32 = 1 << 5;
pub const SET_REPEAT_PENALTY: u32 = 1 << 6;
pub const SET_REPEAT_LAST_N: u32 = 1 << 7;
pub const SET_FREQUENCY_PENALTY: u32 = 1 << 8;
pub const SET_PRESENCE_PENALTY: u32 = 1 << 9;

/// The members this module reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    Temperature,
    TopK,
    TopP,
    MinP,
    MinKeep,
    Seed,
    RepeatPenalty,
    RepeatLastN,
    FrequencyPenalty,
    PresencePenalty,
    Logprobs,
    TopLogprobs,
    Mirostat,
    MirostatTau,
    MirostatEta,
    TypicalP,
    TfsZ,
    DynatempRange,
    DynatempExponent,
    TopNSigma,
    XtcProbability,
    XtcThreshold,
    DryMultiplier,
    DryBase,
    DryAllowedLength,
    DryPenaltyLastN,
    DrySequenceBreakers,
}

/// Each field's name and the code of an error about it.
const FIELDS: [(Field, &str, &str); 27] = [
    (Field::Temperature, "temperature", "invalid_temperature"),
    (Field::TopK, "top_k", "invalid_top_k"),
    (Field::TopP, "top_p", "invalid_top_p"),
    (Field::MinP, "min_p", "invalid_min_p"),
    (Field::MinKeep, "min_keep", "invalid_min_keep"),
    (Field::Seed, "seed", "invalid_seed"),
    (Field::RepeatPenalty, "repeat_penalty", "invalid_repeat_penalty"),
    (Field::RepeatLastN, "repeat_last_n", "invalid_repeat_last_n"),
    (Field::FrequencyPenalty, "frequency_penalty", "invalid_frequency_penalty"),
    (Field::PresencePenalty, "presence_penalty", "invalid_presence_penalty"),
    (Field::Logprobs, "logprobs", "invalid_logprobs"),
    (Field::TopLogprobs, "top_logprobs", "invalid_top_logprobs"),
    (Field::Mirostat, "mirostat", LLAMA),
    (Field::MirostatTau, "mirostat_tau", LLAMA),
    (Field::MirostatEta, "mirostat_eta", LLAMA),
    (Field::TypicalP, "typical_p", LLAMA),
    (Field::TfsZ, "tfs_z", LLAMA),
    (Field::DynatempRange, "dynatemp_range", LLAMA),
    (Field::DynatempExponent, "dynatemp_exponent", LLAMA),
    (Field::TopNSigma, "top_n_sigma", LLAMA),
    (Field::XtcProbability, "xtc_probability", LLAMA),
    (Field::XtcThreshold, "xtc_threshold", LLAMA),
    (Field::DryMultiplier, "dry_multiplier", LLAMA),
    (Field::DryBase, "dry_base", LLAMA),
    (Field::DryAllowedLength, "dry_allowed_length", LLAMA),
    (Field::DryPenaltyLastN, "dry_penalty_last_n", LLAMA),
    (Field::DrySequenceBreakers, "dry_sequence_breakers", LLAMA),
];

const LLAMA: &str = "invalid_sampling";
const UNSUPPORTED: &str = "unsupported_sampling";

/// The largest integer every JSON reader keeps exact.
const MAX_EXACT_INTEGER: i64 = (1 << 53) - 1;
const MAX_LOGPROBS: i64 = 20;

/// Whether a request with this member would sample another distribution than
/// it asks for: the draft, sampler order and sampler options gufo lacks.
fn unsupported(name: &[u8], value: Kind) -> bool {
    if name == b"logit_bias" {
        return !matches!(value, Kind::Null | Kind::Object { empty: true });
    }
    name.starts_with(b"draft_")
        || name.ends_with(b"_draft")
        || matches!(name, b"draft" | b"speculative" | b"samplers")
        || name.starts_with(b"xtc_")
        || name.starts_with(b"dry_")
}

/// The members of a request body that matter here.
#[derive(Debug, Default)]
pub struct Members<'a> {
    values: [Option<Kind>; FIELDS.len()],
    /// The first member no request may have.
    unsupported: Option<&'a [u8]>,
}

impl<'a> Members<'a> {
    /// The members of `body`, which has none when it is not an object.
    pub fn of(body: &'a Value) -> Self {
        let mut members = Self::default();
        for (name, value) in body.as_object().map_or(&[][..], |object| object.members()) {
            members.add(name.as_bytes(), Kind::from(value));
        }
        members
    }

    /// Adds the next member; of two with one name the first counts.
    pub fn add(&mut self, name: &'a [u8], value: Kind) {
        if let Some(index) = FIELDS.iter().position(|(_, known, _)| known.as_bytes() == name) {
            self.values[index].get_or_insert(value);
        } else if self.unsupported.is_none() && unsupported(name, value) {
            self.unsupported = Some(name);
        }
    }

    fn get(&self, field: Field) -> Option<Kind> {
        self.values[field as usize]
    }

    /// The member unless it is null, which counts as absent.
    fn non_null(&self, field: Field) -> Option<Kind> {
        self.get(field).filter(|value| *value != Kind::Null)
    }

    /// A number a 32-bit float can hold; `None` when absent.
    fn float(&self, field: Field, nullable: bool) -> Outcome<Option<f32>> {
        let value = if nullable { self.non_null(field) } else { self.get(field) };
        let max = f64::from(f32::MAX);
        match value {
            None => Ok(None),
            Some(Kind::Number(number)) if (-max..=max).contains(&number) => Ok(Some(number as f32)),
            Some(_) => {
                let (_, name, code) = FIELDS[field as usize];
                Err(bad_request(code, format!("'{name}' must be a finite number")))
            }
        }
    }

    /// An integer from `min` to `max`; `None` when absent.
    fn integer(&self, field: Field, min: i64, max: i64, nullable: bool) -> Outcome<Option<i64>> {
        let value = if nullable { self.non_null(field) } else { self.get(field) };
        match value {
            None => Ok(None),
            Some(Kind::Number(number))
                if number.floor() == number && (min as f64..=max as f64).contains(&number) =>
            {
                Ok(Some(number as i64))
            }
            Some(_) => {
                let (_, name, code) = FIELDS[field as usize];
                Err(bad_request(
                    code,
                    format!("'{name}' must be an integer between {min} and {max}"),
                ))
            }
        }
    }

    /// A llama.cpp sampler option: any finite number; `None` when absent.
    fn llama(&self, field: Field) -> Outcome<Option<f64>> {
        match self.non_null(field) {
            None => Ok(None),
            Some(Kind::Number(number)) if number.is_finite() => Ok(Some(number)),
            Some(_) => {
                Err(bad_request(LLAMA, format!("'{}' must be a finite number", name(field))))
            }
        }
    }

    /// A llama.cpp token window.
    fn window(&self, field: Field) -> Outcome<Option<f64>> {
        let value = self.llama(field)?;
        if value.is_some_and(|value| {
            value.floor() != value || !(0.0..=f64::from(i32::MAX)).contains(&value)
        }) {
            return Err(bad_request(
                LLAMA,
                format!("'{}' must be an integer between 0 and {}", name(field), i32::MAX),
            ));
        }
        Ok(value)
    }

    /// llama.cpp sampler fields that gufo does not implement. A field that is
    /// absent, null, or set to a value that leaves llama.cpp's sampler chain
    /// unchanged is ignored, so clients that always send their sampler
    /// settings (Open WebUI 0.12 sends mirostat 0) still work. A value that
    /// would activate one of these samplers is rejected rather than sampling
    /// another distribution. Neutral values follow llama.cpp: the server's
    /// clamps and each sampler's early return.
    fn neutral_llama_samplers(&self) -> Outcome<()> {
        let mirostat = self.llama(Field::Mirostat)?;
        self.llama(Field::MirostatTau)?;
        self.llama(Field::MirostatEta)?;
        let typical_p = self.llama(Field::TypicalP)?;
        self.llama(Field::TfsZ)?;
        let dynatemp_range = self.llama(Field::DynatempRange)?;
        self.llama(Field::DynatempExponent)?;
        let top_n_sigma = self.llama(Field::TopNSigma)?;
        let xtc_probability = self.llama(Field::XtcProbability)?;
        let xtc_threshold = self.llama(Field::XtcThreshold)?;
        let dry_multiplier = self.llama(Field::DryMultiplier)?;
        self.llama(Field::DryBase)?;
        self.window(Field::DryAllowedLength)?;
        let dry_penalty_last_n = self.window(Field::DryPenaltyLastN)?;
        if !matches!(
            self.non_null(Field::DrySequenceBreakers),
            None | Some(Kind::Array { texts: true })
        ) {
            return Err(bad_request(
                LLAMA,
                "'dry_sequence_breakers' must be a nonempty array of strings",
            ));
        }

        // mirostat_tau/eta only matter with mirostat 1 or 2, dynatemp_exponent
        // only with a positive dynatemp_range, and llama.cpp no longer has TFS.
        // XTC acts only when the clamped probability is positive and the
        // clamped threshold is at most 0.5 (llama.cpp defaults: 0.0 and 0.1).
        let xtc = xtc_probability.unwrap_or(0.0).clamp(0.0, 1.0) > 0.0
            && xtc_threshold.unwrap_or(0.1).clamp(0.0, 1.0) <= 0.5;
        // DRY acts only with a nonzero multiplier and a nonzero window
        // (common.h defaults 0.0 and 64; the server limits the window to
        // [0, INT32_MAX]). The sampler skips dry_base < 1, but the server
        // replaces such a base with its default first, so dry_base never
        // disables DRY.
        let dry = dry_multiplier.unwrap_or(0.0) != 0.0 && dry_penalty_last_n.unwrap_or(64.0) != 0.0;
        let active = [
            (Field::Mirostat, mirostat.is_some_and(|value| value > 0.0)),
            (Field::TypicalP, typical_p.is_some_and(|value| value < 1.0)),
            (Field::DynatempRange, dynatemp_range.is_some_and(|value| value > 0.0)),
            (Field::TopNSigma, top_n_sigma.is_some_and(|value| value > 0.0)),
            (Field::XtcProbability, xtc),
            (Field::DryMultiplier, dry),
        ];
        match active.iter().find(|(_, active)| *active) {
            None => Ok(()),
            Some((field, _)) => Err(bad_request(
                UNSUPPORTED,
                format!(
                    "request field '{}' is not supported with a value that enables it",
                    name(*field)
                ),
            )),
        }
    }

    /// The sampling options the request sets.
    pub fn sampling(&self) -> Outcome<GufoChatSampling> {
        if let Some(name) = self.unsupported {
            let name = String::from_utf8_lossy(name);
            return Err(bad_request(
                UNSUPPORTED,
                format!("request field '{name}' is not supported"),
            ));
        }
        self.neutral_llama_samplers()?;

        let window = i64::from(u32::MAX);
        let mut out = GufoChatSampling::default();
        let mut set = 0;
        let mut put = |bit: u32| set |= bit;
        if let Some(value) = self.float(Field::Temperature, true)? {
            out.temperature = value;
            put(SET_TEMPERATURE);
        }
        if let Some(value) = self.integer(Field::TopK, 0, i64::from(i32::MAX), false)? {
            out.top_k = value as i32;
            put(SET_TOP_K);
        }
        if let Some(value) = self.float(Field::TopP, true)? {
            out.top_p = value;
            put(SET_TOP_P);
        }
        if let Some(value) = self.float(Field::MinP, false)? {
            out.min_p = value;
            put(SET_MIN_P);
        }
        if let Some(value) = self.integer(Field::MinKeep, 0, window, false)? {
            out.min_keep = value as u64;
            put(SET_MIN_KEEP);
        }
        if let Some(value) = self.integer(Field::Seed, -1, MAX_EXACT_INTEGER, true)? {
            out.seed = value;
            put(SET_SEED);
        }
        if let Some(value) = self.float(Field::RepeatPenalty, false)? {
            out.repeat_penalty = value;
            put(SET_REPEAT_PENALTY);
        }
        if let Some(value) = self.integer(Field::RepeatLastN, 0, window, false)? {
            out.repeat_last_n = value as u64;
            put(SET_REPEAT_LAST_N);
        }
        if let Some(value) = self.float(Field::FrequencyPenalty, true)? {
            out.frequency_penalty = value;
            put(SET_FREQUENCY_PENALTY);
        }
        if let Some(value) = self.float(Field::PresencePenalty, true)? {
            out.presence_penalty = value;
            put(SET_PRESENCE_PENALTY);
        }
        out.set = set;

        // Check the original JSON number, not the narrowed float: 1.00000001
        // must not round into the permitted top-p range. Native sampler
        // controls may be broader; these bounds implement the public API.
        for (field, min, max) in [
            (Field::Temperature, 0.0, 2.0),
            (Field::TopP, 0.0, 1.0),
            (Field::MinP, 0.0, 1.0),
            (Field::FrequencyPenalty, -2.0, 2.0),
            (Field::PresencePenalty, -2.0, 2.0),
        ] {
            if let Some(Kind::Number(number)) = self.get(field)
                && !(min..=max).contains(&number)
            {
                let (_, name, code) = FIELDS[field as usize];
                return Err(bad_request(
                    code,
                    format!("'{name}' must be between {min:.6} and {max:.6}"),
                ));
            }
        }
        Ok(out)
    }

    /// How many alternatives per token Chat Completions returns; `None`
    /// without logprobs.
    pub fn chat_logprobs(&self) -> Outcome<Option<u32>> {
        let enabled = match self.non_null(Field::Logprobs) {
            None => false,
            Some(Kind::Bool(enabled)) => enabled,
            Some(_) => {
                return Err(bad_request("invalid_logprobs", "'logprobs' must be a boolean"));
            }
        };
        let count = self.integer(Field::TopLogprobs, 0, MAX_LOGPROBS, true)?.unwrap_or(0);
        if !enabled && count > 0 {
            return Err(bad_request(
                "invalid_top_logprobs",
                "'top_logprobs' requires 'logprobs': true",
            ));
        }
        Ok(enabled.then_some(count as u32))
    }

    /// The same for Responses, whose 'include' asks for them.
    pub fn responses_logprobs(&self, include: Option<&Value>) -> Outcome<Option<u32>> {
        let refused = || bad_request("invalid_include", "'include' must be an array of strings");
        let items = match include {
            None | Some(Value::Null) => &[][..],
            Some(include) => include.as_array().ok_or_else(refused)?,
        };
        let mut enabled = false;
        for item in items {
            enabled |= item.as_str().ok_or_else(refused)? == "message.output_text.logprobs";
        }
        let count = self.integer(Field::TopLogprobs, 0, MAX_LOGPROBS, true)?.unwrap_or(0);
        Ok(enabled.then_some(count as u32))
    }

    /// The same for raw Completions, whose 'logprobs' is the count.
    pub fn completion_logprobs(&self) -> Outcome<Option<u32>> {
        let count = self.integer(Field::Logprobs, 0, MAX_LOGPROBS, true)?;
        Ok(count.map(|count| count as u32))
    }
}

fn name(field: Field) -> &'static str {
    FIELDS[field as usize].1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Failure;
    use gufo_json::{Limits, parse_value};

    fn parse(text: &str) -> Value {
        parse_value(text.as_bytes(), Limits::NONE).unwrap()
    }

    fn sampling(text: &str) -> Outcome<GufoChatSampling> {
        Members::of(&parse(text)).sampling()
    }

    fn message<T: std::fmt::Debug>(result: Outcome<T>) -> String {
        match result.unwrap_err() {
            Failure::Rejected(rejection) => format!("{}: {}", rejection.code, rejection.message),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_table_is_in_field_order() {
        for (index, (field, _, _)) in FIELDS.iter().enumerate() {
            assert_eq!(*field as usize, index);
        }
    }

    #[test]
    fn only_present_options_are_set() {
        assert_eq!(sampling("{}").unwrap(), GufoChatSampling::default());
        assert_eq!(sampling("[1]").unwrap(), GufoChatSampling::default());
        let set = sampling(r#"{"seed":null,"top_k":3,"temperature":0,"min_keep":4294967295}"#);
        assert_eq!(
            set.unwrap(),
            GufoChatSampling {
                set: SET_TEMPERATURE | SET_TOP_K | SET_MIN_KEEP,
                top_k: 3,
                min_keep: 4_294_967_295,
                ..Default::default()
            }
        );
        assert_eq!(sampling(r#"{"seed":9007199254740991}"#).unwrap().seed, MAX_EXACT_INTEGER);
    }

    #[test]
    fn ranges_check_the_number_before_it_narrows() {
        assert_eq!(sampling(r#"{"top_p":0.99999999}"#).unwrap().top_p, 1.0);
        assert_eq!(
            message(sampling(r#"{"top_p":1.00000001}"#)),
            "invalid_top_p: 'top_p' must be between 0.000000 and 1.000000"
        );
        assert_eq!(
            message(sampling(r#"{"presence_penalty":-3}"#)),
            "invalid_presence_penalty: 'presence_penalty' must be between -2.000000 and 2.000000"
        );
        // Every type is read before any range is checked.
        assert_eq!(
            message(sampling(r#"{"temperature":9,"min_p":"x"}"#)),
            "invalid_min_p: 'min_p' must be a finite number"
        );
    }

    #[test]
    fn values_no_json_has_are_rejected() {
        for number in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for name in ["temperature", "top_k", "mirostat", "dry_base"] {
                let mut members = Members::default();
                members.add(name.as_bytes(), Kind::Number(number));
                assert!(members.sampling().is_err(), "{name} {number}");
            }
        }
    }

    #[test]
    fn the_first_of_two_members_counts() {
        let mut members = Members::default();
        members.add(b"top_k", Kind::Number(3.0));
        members.add(b"top_k", Kind::Text);
        members.add(b"draft_a", Kind::Null);
        assert_eq!(
            message(members.sampling()),
            "unsupported_sampling: request field 'draft_a' is not supported"
        );
        members.unsupported = None;
        assert_eq!(members.sampling().unwrap().top_k, 3);
    }

    #[test]
    fn llama_samplers_must_stay_off() {
        for body in [
            r#"{"mirostat":0,"typical_p":1,"xtc_probability":0.5,"xtc_threshold":0.51}"#,
            r#"{"dry_multiplier":1,"dry_penalty_last_n":0,"dry_sequence_breakers":["a"]}"#,
            r#"{"logit_bias":{},"drafts":1,"dry":2}"#,
        ] {
            assert_eq!(sampling(body).unwrap().set, 0, "{body}");
        }
        for (body, name) in [
            (r#"{"xtc_probability":0.5}"#, "xtc_probability"),
            (r#"{"dry_multiplier":-1}"#, "dry_multiplier"),
            (r#"{"typical_p":0.9,"top_n_sigma":1}"#, "typical_p"),
        ] {
            assert_eq!(
                message(sampling(body)),
                format!(
                    "unsupported_sampling: request field '{name}' is not supported with a value that enables it"
                )
            );
        }
    }

    #[test]
    fn logprobs_follow_each_api() {
        let chat = |text: &str| Members::of(&parse(text)).chat_logprobs();
        let raw = |text: &str| Members::of(&parse(text)).completion_logprobs();
        assert_eq!(chat("{}").unwrap(), None);
        assert_eq!(chat(r#"{"logprobs":true}"#).unwrap(), Some(0));
        assert_eq!(chat(r#"{"logprobs":true,"top_logprobs":20}"#).unwrap(), Some(20));
        assert_eq!(chat(r#"{"logprobs":false,"top_logprobs":0}"#).unwrap(), None);
        assert_eq!(
            message(chat(r#"{"top_logprobs":1}"#)),
            "invalid_top_logprobs: 'top_logprobs' requires 'logprobs': true"
        );
        assert_eq!(raw(r#"{"logprobs":null}"#).unwrap(), None);
        assert_eq!(raw(r#"{"logprobs":0}"#).unwrap(), Some(0));
        assert_eq!(
            message(raw(r#"{"logprobs":true}"#)),
            "invalid_logprobs: 'logprobs' must be an integer between 0 and 20"
        );
    }
}
