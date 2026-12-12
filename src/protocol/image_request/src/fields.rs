//! The members of an OpenAI request, from a JSON body or a multipart form,
//! with the semantics of `json::Value::find`: null counts as present.

use crate::form::Entry;
use crate::{Outcome, bad_request, named};
use gufo_json::access::number;
use gufo_json::{Object, Value};

#[derive(Clone, Copy)]
pub enum Item<'a> {
    Json(&'a Value),
    Bytes(&'a [u8]),
}

#[derive(Clone, Copy)]
pub enum Fields<'a> {
    Json(&'a Object),
    Form(&'a [(Vec<u8>, Entry)]),
}

impl<'a> Fields<'a> {
    /// The first member named `name`.
    pub fn find(self, name: &str) -> Option<Item<'a>> {
        match self {
            Self::Json(object) => object.get(name).map(Item::Json),
            Self::Form(fields) => fields.iter().find(|(key, _)| key == name.as_bytes()).map(
                |(_, entry)| match entry {
                    Entry::Json(value) => Item::Json(value),
                    Entry::Bytes(bytes) => Item::Bytes(bytes),
                },
            ),
        }
    }

    /// `String(fields, name, fallback)`: a form text field or a JSON string.
    pub fn text(self, name: &str, fallback: &'a [u8]) -> Outcome<&'a [u8]> {
        match self.find(name) {
            None => Ok(fallback),
            Some(Item::Bytes(bytes)) => Ok(bytes),
            Some(Item::Json(Value::String(text))) => Ok(text.as_bytes()),
            Some(_) => named(format!("{name} must be a string")),
        }
    }

    /// `Real`: a number in `[low, high]`, or `message`.
    pub fn real(
        self,
        name: &str,
        low: f64,
        high: f64,
        message: &'static str,
    ) -> Outcome<Option<f64>> {
        match self.find(name).map(Item::number) {
            None => Ok(None),
            Some(Some(value)) if (low..=high).contains(&value) => Ok(Some(value)),
            Some(_) => bad_request(message),
        }
    }

    /// `Number`: a whole number in `[low, high]`, or "invalid NAME".
    pub fn whole(self, name: &str, low: u64, high: u64) -> Outcome<Option<u64>> {
        let range = low as f64..=high as f64;
        match self.find(name).map(Item::number) {
            None => Ok(None),
            Some(Some(value)) if range.contains(&value) && value.floor() == value => {
                Ok(Some(value as u64))
            }
            Some(_) => named(format!("invalid {name}")),
        }
    }
}

impl Item<'_> {
    /// A JSON number; form text is never one.
    fn number(self) -> Option<f64> {
        match self {
            Self::Json(value) => number(value),
            Self::Bytes(_) => None,
        }
    }
}
