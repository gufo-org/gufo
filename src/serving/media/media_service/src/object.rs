//! An object job: one 3D file.

use crate::work::{CANCELLED, CONTENT, Held, Member, Stop, Task, Turn, fail, write_file};

/// An object runner and its request.
pub trait ObjectRunner {
    /// The object's file and the seed it was made with.
    fn generate(&mut self) -> Result<(&[u8], Option<u64>), Stop>;
    /// Adds the runner's telemetry to the job's metadata.
    fn set_telemetry(&mut self);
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
    let (data, seed) = {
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
    runner.set_telemetry();
    Ok(())
}
