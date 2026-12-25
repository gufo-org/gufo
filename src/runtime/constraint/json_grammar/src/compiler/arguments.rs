//! Members in any order, each at most once.

use std::collections::{BTreeMap, BTreeSet};

use super::{Compiler, byte};
use crate::error::{Result, invalid};
use crate::grammar::ArgumentSet;
use crate::matcher::MAX_STATES;
use crate::work;

/// Up to this many members, every subset is a rule. Wider lists keep the
/// members read in the request's state, instead of compiling all 2^N subsets.
const MAX_SUBSET_MEMBERS: usize = 10;

pub type Names<'n> = BTreeSet<&'n str>;

fn mask(names: &[String], wanted: &Names<'_>) -> u32 {
    names
        .iter()
        .enumerate()
        .filter(|(_, name)| wanted.contains(name.as_str()))
        .fold(0, |mask, (i, _)| mask | 1 << i)
}

impl Compiler<'_> {
    /// Native models choose argument order: `rules` in any order, with every
    /// name in `required` and, unless there are none, in one of the
    /// `alternatives`.
    pub(super) fn arguments(
        &self,
        names: &[String],
        rules: &[u32],
        required: &Names<'_>,
        alternatives: &BTreeSet<Names<'_>>,
    ) -> Result<u32> {
        // Each alternative looks for, and copies, the required names.
        let looked_up = alternatives
            .iter()
            .map(|alternative| names.len() + required.len() + alternative.len())
            .sum::<usize>();
        self.work.charge(work::MEMBER * (names.len() + looked_up) as u64)?;
        if names.len() <= MAX_SUBSET_MEMBERS {
            let common = mask(names, required);
            let mut accepted: BTreeSet<u32> =
                alternatives.iter().map(|names_| common | mask(names, names_)).collect();
            if accepted.is_empty() {
                accepted.insert(common);
            }
            let ends = |used: u32| accepted.iter().any(|&needed| used & needed == needed);
            return self.subset(rules, &ends, 0, &mut BTreeMap::new());
        }
        if alternatives.is_empty() {
            return self.wide_arguments(names, rules, required);
        }
        let mut remaining = BTreeSet::new();
        for alternative in alternatives {
            let more: Names<'_> = alternative.difference(required).copied().collect();
            if more.is_empty() {
                return self.arguments(names, rules, required, &BTreeSet::new());
            }
            remaining.insert(more);
        }
        // Each alternative has a state of its own. Bound the initial
        // expansion to the same budget as the ordinary matcher.
        if remaining.len() > MAX_STATES / names.len() {
            return invalid("native argument alternatives exceed the state limit");
        }
        let choices = remaining
            .iter()
            .map(|more| {
                let required = more.union(required).copied().collect();
                self.arguments(names, rules, &required, &BTreeSet::new())
            })
            .collect::<Result<Vec<u32>>>()?;
        self.rules.alt(&choices)
    }

    fn wide_arguments(&self, names: &[String], rules: &[u32], required: &Names<'_>) -> Result<u32> {
        let mut set =
            ArgumentSet { members: rules.to_vec(), required: vec![0; names.len().div_ceil(64)] };
        for (i, name) in names.iter().enumerate() {
            if required.contains(name.as_str()) {
                set.required[i / 64] |= 1 << (i % 64);
            }
        }
        self.rules.argument_set(set)
    }

    /// The members not in `used`, until `ends` admits the end.
    fn subset(
        &self,
        members: &[u32],
        ends: &dyn Fn(u32) -> bool,
        used: u32,
        known: &mut BTreeMap<u32, u32>,
    ) -> Result<u32> {
        if let Some(&known) = known.get(&used) {
            return Ok(known);
        }
        let mut choices = Vec::new();
        for (i, &member) in members.iter().enumerate() {
            if used & 1 << i == 0 {
                choices.push(vec![member, self.subset(members, ends, used | 1 << i, known)?]);
            }
        }
        if ends(used) {
            choices.push(vec![]);
        }
        let id = self.rules.rule(choices)?;
        known.insert(used, id);
        Ok(id)
    }

    /// A closed object's members in any order, each at most once, the
    /// required ones all present: one member, then the others each after a
    /// comma.
    pub(super) fn any_order_members(
        &self,
        names: &[String],
        members: &[u32],
        required: &Names<'_>,
    ) -> Result<u32> {
        let ws = self.base.ws;
        let later = members
            .iter()
            .map(|&member| self.rules.seq(vec![ws, byte(b','), ws, member]))
            .collect::<Result<Vec<u32>>>()?;
        let mut choices = Vec::new();
        if required.is_empty() {
            choices.push(vec![]);
        }
        let needed = if names.len() <= MAX_SUBSET_MEMBERS { mask(names, required) } else { 0 };
        let mut known = BTreeMap::new();
        for (i, &member) in members.iter().enumerate() {
            let rest = if names.len() > MAX_SUBSET_MEMBERS {
                self.work.charge(2 * work::MEMBER * (names.len() + required.len()) as u64)?;
                // One argument set without each first member.
                let without = |j: &usize| *j != i;
                let others = (0..names.len()).filter(without);
                let rules: Vec<u32> = others.clone().map(|j| later[j]).collect();
                let others: Vec<String> = others.map(|j| names[j].clone()).collect();
                let mut required = required.clone();
                required.remove(names[i].as_str());
                self.arguments(&others, &rules, &required, &BTreeSet::new())?
            } else {
                let ends = |used: u32| used & needed == needed;
                self.subset(&later, &ends, 1 << i, &mut known)?
            };
            choices.push(vec![member, rest]);
        }
        self.rules.rule(choices)
    }
}
