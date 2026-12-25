//! An object job: one 3D file.

use crate::work::{CANCELLED, CONTENT, Held, Member, Stop, Task, Turn, fail, write_file};

/// What a runner made.
#[derive(Debug, Clone, Copy)]
pub struct ObjectResult<'a> {
    pub data: &'a [u8],
    pub seed: Option<u64>,
    /// A JSON object, or empty.
    pub telemetry: &'a [u8],
}

/// An object runner and its request.
pub trait ObjectRunner {
    fn generate(&mut self) -> Result<ObjectResult<'_>, Stop>;
}

fn media_type(format: &[u8]) -> &'static str {
    match format {
        b"glb" => "model/gltf-binary",
        b"gltf" => "model/gltf+json",
        b"obj" => "model/obj",
        b"stl" => "model/stl",
        _ => "application/octet-stream",
    }
}

pub fn run_object(
    task: &impl Task,
    runner: &mut impl ObjectRunner,
    turn: &impl Turn,
    format: &[u8],
) -> Result<(), Stop> {
    let ObjectResult { data, seed, telemetry } = {
        let _held = Held::take(turn, CANCELLED)?;
        if task.cancelled() {
            return fail(CANCELLED);
        }
        runner.generate()?
    };
    if data.is_empty() {
        return fail("the model returned no object");
    }
    write_file(task, CONTENT, data)?;
    task.publish(CONTENT, media_type(format));
    let mut metadata = vec![("format", Member::text(format))];
    if let Some(seed) = seed {
        metadata.push(("seed", Member::Number(seed as f64)));
    }
    task.set_metadata(&metadata);
    task.set_telemetry(telemetry);
    Ok(())
}
