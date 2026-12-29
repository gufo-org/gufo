# References and shapes of a video runner

- `VideoRequest::reference_paths` (`src/ext/video.hpp`) lists images, videos and
  audio files that the video follows, in the order the prompt numbers them.
  Their content says which kind each is. They exclude `first_frame_path` and
  `last_frame_path`. A runner that does not support them must report an error
  when the list is not empty.
- `VideoProvider::check_references` (default null) says whether the runner can
  follow the files of a request. The host calls it before a job is queued, and
  refuses references for a provider without it.
- `VideoProvider::reference_seconds` (default null) gives the length of a video
  whose request names none, from the files it follows. Without it, or when it
  returns an empty string, the HTTP API refuses such a request and `gufo video`
  keeps the preset's length.
- `VideoParameters::aspect_ratio` (default empty) asks for a shape, `"16:9"`,
  within the pixel budget of the sizes.
- `platform::RunCapture` (`src/platform/os/process.hpp`) has an overload with
  `CaptureOptions`: the most output to accept, and a cancellation check.
- A component of a model in `extension.json` may omit its `option`; its `entry`
  must then name a file. `gufo model install` downloads it beside the other
  components, where the model finds it, and prints no option for it.

Requests and metadata without them work as before. Rebuild runners and providers
against the new header.
