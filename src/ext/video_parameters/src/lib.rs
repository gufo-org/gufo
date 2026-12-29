//! `ext::VideoParameters` (src/ext/video.hpp) in Rust, and its C form
//! (include/gufo/video_parameters.h), which `cpp/video_parameters.hpp`
//! converts. The rules for the values are the video provider's.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub use gufo_ffi::Text as GufoVideoParametersBytes;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoVideoParameters {
    pub preset: GufoVideoParametersBytes,
    pub internal_width: i32,
    pub internal_height: i32,
    pub output_width: i32,
    pub output_height: i32,
    pub frames: i32,
    pub evaluations: i32,
    pub active_blocks: i32,
    pub reuse_interval: i32,
    pub row_parallel_attention: bool,
    pub decode_audio: bool,
    pub mux: bool,
    pub selected_frames: *const i32,
    pub selected_frame_count: usize,
    pub aspect_ratio: GufoVideoParametersBytes,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parameters {
    /// As C++ has it, which need not be UTF-8.
    pub preset: Vec<u8>,
    pub internal_width: i32,
    pub internal_height: i32,
    pub output_width: i32,
    pub output_height: i32,
    pub frames: i32,
    pub evaluations: i32,
    pub active_blocks: i32,
    pub reuse_interval: i32,
    pub row_parallel_attention: bool,
    pub decode_audio: bool,
    pub mux: bool,
    pub selected_frames: Vec<i32>,
    /// The canvas's shape, "16:9"; empty for the shape of the sizes above.
    pub aspect_ratio: Vec<u8>,
}

/// As a default `ext::VideoParameters`: every number 0, every step on.
impl Default for Parameters {
    fn default() -> Self {
        Self {
            preset: Vec::new(),
            internal_width: 0,
            internal_height: 0,
            output_width: 0,
            output_height: 0,
            frames: 0,
            evaluations: 0,
            active_blocks: 0,
            reuse_interval: 0,
            row_parallel_attention: true,
            decode_audio: true,
            mux: true,
            selected_frames: Vec::new(),
            aspect_ratio: Vec::new(),
        }
    }
}

impl Parameters {
    /// The C form, valid while `self` is.
    pub fn lend(&self) -> GufoVideoParameters {
        GufoVideoParameters {
            preset: GufoVideoParametersBytes::new(&self.preset),
            internal_width: self.internal_width,
            internal_height: self.internal_height,
            output_width: self.output_width,
            output_height: self.output_height,
            frames: self.frames,
            evaluations: self.evaluations,
            active_blocks: self.active_blocks,
            reuse_interval: self.reuse_interval,
            row_parallel_attention: self.row_parallel_attention,
            decode_audio: self.decode_audio,
            mux: self.mux,
            selected_frames: self.selected_frames.as_ptr(),
            selected_frame_count: self.selected_frames.len(),
            aspect_ratio: GufoVideoParametersBytes::new(&self.aspect_ratio),
        }
    }

    /// A copy of what C++ lends, or `None` when there is no memory for it or
    /// a range is null with a length.
    ///
    /// # Safety
    /// The ranges of `parameters` are readable for the call.
    #[allow(unsafe_code)]
    pub unsafe fn read(parameters: &GufoVideoParameters) -> Option<Self> {
        // SAFETY: as the caller guarantees.
        let (preset, frames, aspect_ratio) = unsafe {
            (
                parameters.preset.get()?,
                gufo_ffi::input(parameters.selected_frames, parameters.selected_frame_count)?,
                parameters.aspect_ratio.get()?,
            )
        };
        Some(Self {
            preset: copy(preset)?,
            internal_width: parameters.internal_width,
            internal_height: parameters.internal_height,
            output_width: parameters.output_width,
            output_height: parameters.output_height,
            frames: parameters.frames,
            evaluations: parameters.evaluations,
            active_blocks: parameters.active_blocks,
            reuse_interval: parameters.reuse_interval,
            row_parallel_attention: parameters.row_parallel_attention,
            decode_audio: parameters.decode_audio,
            mux: parameters.mux,
            selected_frames: copy(frames)?,
            aspect_ratio: copy(aspect_ratio)?,
        })
    }
}

/// `values` in memory of their own, or `None` when there is none.
fn copy<T: Copy>(values: &[T]) -> Option<Vec<T>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(values.len()).ok()?;
    copy.extend_from_slice(values);
    Some(copy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_ffi::testing::{OneRefusal, refuse_nth};

    #[global_allocator]
    static ALLOCATOR: OneRefusal = OneRefusal;

    #[test]
    #[allow(unsafe_code)]
    fn the_c_form_keeps_every_value() {
        let parameters = Parameters {
            preset: b"dev \xff".to_vec(),
            internal_width: 1,
            internal_height: 2,
            output_width: 3,
            output_height: 4,
            frames: 5,
            evaluations: 6,
            active_blocks: 7,
            reuse_interval: 8,
            row_parallel_attention: false,
            decode_audio: true,
            mux: false,
            selected_frames: vec![0, 11, 21],
            aspect_ratio: b"16:9".to_vec(),
        };
        for parameters in [parameters, Parameters::default()] {
            // SAFETY: the value lent from is alive.
            assert_eq!(unsafe { Parameters::read(&parameters.lend()) }, Some(parameters.clone()));
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn a_length_without_an_address_is_refused() {
        let parameters = Parameters::default();
        let mut lent = parameters.lend();
        lent.selected_frames = std::ptr::null();
        lent.selected_frame_count = 1;
        // SAFETY: the value lent from is alive, and null is never read.
        assert_eq!(unsafe { Parameters::read(&lent) }, None);
    }

    #[test]
    #[allow(unsafe_code)]
    fn refused_memory_is_reported() {
        let parameters = Parameters {
            preset: vec![b'p'; 2048],
            selected_frames: vec![1; 1024],
            aspect_ratio: vec![b'1'; 2048],
            ..Parameters::default()
        };
        let lent = parameters.lend();
        // Three copies, so a fourth block is never asked for.
        for (nth, asked) in [(1, true), (2, true), (3, true), (4, false)] {
            // SAFETY: the value lent from is alive.
            let read = || unsafe { Parameters::read(&lent) };
            let (read, refused) = refuse_nth(nth, read);
            assert_eq!((read.is_none(), refused), (asked, asked), "{nth}");
        }
    }
}
