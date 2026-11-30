//! Models of reviewed extensions this gufo can install but has neither built
//! in nor installed (catalog.cpp `AddRegistry`), read from each newest
//! compatible release's commit. Local extensions stay authoritative.

use super::catalog::{Catalog, Model, empty, parse_models, strings};
use crate::config::Config;
use crate::error::{Error, Result, parse};
use crate::fields::member_str;
use crate::host::Host;
use crate::index::{self, Release};
use gufo_json::Value;
use std::path::Path;

fn release_models(
    catalog: &mut Catalog,
    release: &Release,
    about: &str,
    text: (Vec<u8>, Vec<u8>),
) -> Result<()> {
    let (manifest, lock) = (parse(&text.0)?, parse(&text.1)?);
    let models = manifest
        .get("models")
        .cloned()
        .unwrap_or(Value::Array(Vec::new()));
    let locked = lock.get("models").cloned().unwrap_or_else(empty);
    let parsed = parse_models(&models, &locked, &release.name, &release.version)?;
    catalog.add(Ok(parsed), &release.name, "not installed")?;
    // Extensions without model declarations only name the weights they
    // recognise, often in several spellings: list each name once.
    let Some(providers) = manifest.get("providers").and_then(Value::as_array) else {
        return Ok(());
    };
    for provider in providers {
        for id in strings(provider, "model_ids")? {
            if catalog
                .models
                .iter()
                .any(|m| m.id.eq_ignore_ascii_case(&id))
            {
                continue;
            }
            catalog.models.try_reserve(1)?;
            catalog.models.push(Model {
                id,
                provider: member_str(provider, "id").to_owned(),
                description: about.to_owned(),
                extension: release.name.clone(),
                extension_version: release.version.clone(),
                extension_status: "not installed",
                ..Model::default()
            });
        }
    }
    Ok(())
}

/// Adds the registry's models; failures become problems.
pub fn add(
    host: &mut impl Host,
    config: &Config,
    catalog: &mut Catalog,
    local: &[&str],
    cache: &Path,
) -> Result<()> {
    let Some(listings) = catalog.problem("extension registry: ", index::list(host, config))? else {
        return Ok(());
    };
    let wanted = listings
        .iter()
        .filter(|l| !local.contains(&l.name.as_str()));
    let releases: Vec<Release> = wanted.filter_map(|l| l.release.clone().ok()).collect();
    let fetched = host.registry_metadata(&releases, cache)?;
    for (release, metadata) in releases.iter().zip(fetched) {
        let listing = listings.iter().find(|listing| listing.name == release.name);
        let about = listing.map_or("", |listing| listing.description.as_str());
        let result = metadata.map_err(Error::Message);
        let result = result.and_then(|text| release_models(catalog, release, about, text));
        catalog.problem(&format!("{}: ", release.name), result)?;
    }
    Ok(())
}
