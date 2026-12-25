//! What both services share: what they answer to, whether they can, and a
//! request's way to the runner.

use crate::gate::Gate;
use crate::request::{Outcome, Raised, Report, Request};
use gufo_serve_host::ServedNames;

pub(crate) struct Core {
    pub(crate) names: ServedNames,
    /// Names every server of the capability answers to.
    pub(crate) builtin: &'static [&'static str],
    /// Or why no request can run.
    pub(crate) ready: Result<(), Vec<u8>>,
    /// Absent when the runner admits overlapping requests itself.
    pub(crate) gate: Option<Gate>,
}

impl Core {
    pub(crate) fn serves(&self, name: &[u8]) -> bool {
        self.names.serves(name) || self.builtin.iter().any(|known| known.as_bytes() == name)
    }

    pub(crate) fn ready(&self) -> Result<(), &[u8]> {
        self.ready.as_ref().copied().map_err(Vec::as_slice)
    }

    /// Runs one request in its turn; the report is there when the runner was
    /// asked.
    pub(crate) fn run(&self, request: &impl Request) -> Result<(Outcome, Option<Report>), Raised> {
        if let Err(reason) = self.ready() {
            request.set_error(reason);
            return Ok((Outcome::NotReady, None));
        }
        let _turn = match &self.gate {
            None => None,
            Some(gate) => match gate.enter(|| request.cancelled())? {
                Ok(turn) => Some(turn),
                Err(refusal) => {
                    request.set_error(refusal.reason().as_bytes());
                    return Ok((Outcome::Refused, None));
                }
            },
        };
        let report = request.run()?;
        Ok((if report.ok { Outcome::Ok } else { Outcome::Failed }, Some(report)))
    }
}
