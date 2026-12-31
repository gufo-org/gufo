//! `gufo model list` (model.cpp `List`): the table and the `--json` report.

use super::catalog::{self, Model};
use super::store::{self, Installed};
use super::{MODEL, bytes, current, is_adapter, link, name, size, source};
use crate::config::Config;
use crate::error::{Result, dump};
use crate::fields::{number, object, string};
use crate::fs;
use crate::host::{Host, Stream, print};
use gufo_json::Value;
use std::path::Path;

const NOTE: &str = concat!(
    "\nInstall an extension with gufo extension install <extension>. Models\n",
    "without a size pin no download; pass their weights to --model.\n",
);

/// A catalog model, an installed one, or both.
struct Row<'a> {
    id: &'a str,
    status: String,
    model: Option<&'a Model>,
    installed: Option<&'a Installed>,
}

impl<'a> Row<'a> {
    fn new(
        id: &'a str,
        status: &str,
        model: Option<&'a Model>,
        installed: Option<&'a Installed>,
    ) -> Self {
        let status = status.to_owned();
        Self { id, status, model, installed }
    }

    fn extension(&self) -> &str {
        match (self.model, self.installed) {
            (Some(model), _) => &model.extension,
            (None, installed) => installed.map_or("", |m| &m.extension),
        }
    }

    fn description(&self) -> &str {
        match (self.model, self.installed) {
            (Some(model), _) => &model.description,
            // An adapter's link tells where it came from.
            (None, Some(m)) if is_adapter(m) => &m.source,
            _ => "",
        }
    }

    /// The size of the default components.
    fn size(&self) -> u64 {
        let defaults = |m: &Model| size(m.components.iter().filter(|c| c.install != "optional"));
        self.model.map_or(0, defaults)
    }
}

fn text(bytes: &[u8]) -> Value {
    Value::String(String::from_utf8_lossy(bytes).into_owned())
}

/// A row of the `--json` report.
fn entry(directory: &Path, row: &Row) -> Result<Value> {
    let downloadable = row.model.is_some_and(|m| !m.components.is_empty());
    let status = row.model.map_or("not installed", |m| m.extension_status);
    let mut members = vec![
        ("id", string(row.id)),
        ("extension", string(row.extension())),
        ("description", string(row.description())),
        ("status", string(&row.status)),
        ("downloadable", Value::Bool(downloadable)),
        ("extensionStatus", string(status)),
    ];
    if let Some(model) = row.model {
        let has =
            |role| row.installed.is_some_and(|m| catalog::find(&m.components, role).is_some());
        let mut components = Vec::new();
        for c in &model.components {
            components.push(object([
                ("role", string(&c.role)),
                ("option", string(&c.option)),
                ("install", string(c.install)),
                ("source", string(&format!("{}@{}", c.repo, c.revision))),
                ("bytes", number(size([c]))?),
                ("installed", Value::Bool(has(c.role.as_bytes()))),
            ])?);
        }
        members.extend([
            ("extensionVersion", string(&model.extension_version)),
            ("provider", string(&model.provider)),
            ("license", string(&model.license)),
            ("defaultBytes", number(row.size())?),
            ("components", Value::Array(components)),
        ]);
    }
    // Where updates look, for what a repository or a link installed.
    if let Some(m) = row.installed.filter(|m| !m.source.is_empty()) {
        members.push(("source", string(&m.source)));
    }
    // The path the last `--model` component, or an adapter, gives its option.
    if let Some(m) = row.installed
        && let Some(c) =
            m.components.iter().rev().find(|c| [MODEL, link::OPTION].contains(&&c.option[..]))
    {
        let path = store::entry_path(directory, &m.id, c);
        members.push(("path", text(fs::bytes(&path))));
    }
    object(members)
}

/// The table, padding each cell to its column's width in bytes.
fn table(rows: &[Row]) -> String {
    let width =
        |minimum, field: fn(&Row) -> usize| rows.iter().map(field).fold(minimum, usize::max);
    let widths = [
        width(2, |r| r.id.len()),
        width(9, |r| r.extension().len()),
        8,
        width(6, |r| r.status.len()),
    ];
    let line = |cells: [&str; 4], description: &str| {
        let mut line = String::from("  ");
        for (cell, width) in cells.iter().zip(widths) {
            line += cell;
            line += &" ".repeat(width - width.min(cell.len()) + 2);
        }
        line + description + "\n"
    };
    let mut table = line(["ID", "EXTENSION", "SIZE", "STATUS"], "DESCRIPTION");
    for row in rows {
        let size = match row.size() {
            0 => String::new(),
            size => bytes(size),
        };
        let cells = [row.id, row.extension(), &size, &row.status];
        table += &line(cells, row.description());
    }
    table
}

pub fn list(host: &mut impl Host, config: &Config, json: bool, registry: bool) -> Result<i32> {
    let models = catalog::load(host, config, registry)?;
    let directory = store::directory(config)?;
    let installed = store::read(&directory)?;
    let mut rows = Vec::new();
    for model in &models.models {
        let found = installed.iter().find(|m| m.id == model.id && !is_adapter(m));
        let status = match (found, model.extension_status) {
            (Some(found), _) if model.components.is_empty() || current(found, model)? => {
                "installed"
            }
            (Some(_), _) => "update available",
            (None, "not installed") => "extension not installed",
            (None, _) => "available",
        };
        rows.push(Row::new(&model.id, status, Some(model), found));
    }
    let undeclared =
        installed.iter().filter(|m| is_adapter(m) || models.find(m.id.as_bytes()).is_none());
    for model in undeclared {
        let (id, status) = match model.source.is_empty() {
            false => (name(model), "installed"),
            true => (&model.id[..], "installed, no loaded extension offers it"),
        };
        rows.push(Row::new(id, status, None, Some(model)));
    }
    rows.sort_by(|a, b| a.id.cmp(b.id));
    if json {
        let entries = rows.iter().map(|row| entry(&directory, row));
        let sources = source::sources(host)?.into_iter().map(|(owner, extension)| {
            object([("owner", string(&owner)), ("extension", string(&extension))])
        });
        let problems = models.problems.iter().map(|p| text(p)).collect();
        let report = object([
            ("store", text(fs::bytes(&directory))),
            ("problems", Value::Array(problems)),
            ("models", Value::Array(entries.collect::<Result<_>>()?)),
            ("sources", Value::Array(sources.collect::<Result<_>>()?)),
        ])?;
        let report = dump(&report)? + "\n";
        return host.write(Stream::Out, report.as_bytes()).map(|()| 0);
    }
    for problem in &models.problems {
        print(host, Stream::Err, &[b"Warning: ", problem, b"\n"])?;
    }
    let heading = [&b"Models (installed in "[..], fs::bytes(&directory), b"):\n"];
    host.write(Stream::Out, &heading.concat())?;
    for row in &mut rows {
        if let (Some(installed), Some(_)) = (row.installed, row.model) {
            let roles: Vec<&str> = installed.components.iter().map(|c| &c.role[..]).collect();
            row.status += &format!(" ({})", roles.join(", "));
        }
    }
    host.write(Stream::Out, table(&rows).as_bytes())?;
    let offered = |row: &Row| row.model.is_some_and(|m| m.extension_status == "not installed");
    if rows.iter().any(offered) {
        host.write(Stream::Out, NOTE.as_bytes())?;
    }
    // Registering the sources may print the module loader's warnings: after
    // the table, as C++ did.
    for (owner, extension) in &source::sources(host)? {
        let usage = format!("gufo model install {owner}/<NAME>\n(https://huggingface.co/{owner})");
        say!(host, Out, "\nAny {extension} model installs by its repository: {usage}\n")?;
    }
    Ok(0)
}
