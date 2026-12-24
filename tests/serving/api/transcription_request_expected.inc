// Outcomes the request test pins, written by
// tests/serving/api/record_outcomes.py run with --record. They were
// first recorded when they matched the frozen copy of the C++ handler the
// Rust decoder replaced, on every body, before that copy was retired.
// clang-format off
const std::string_view kEdgeOutcomes[] = {
    std::string_view("405 method_not_allowed: HTTP method is not supported for this transcription endpoint\n{\"error\":{\"message\":\"HTTP method is not supported for this transcription endpoint\",\"type\":\"invalid_request_error\",\"code\":\"method_not_allowed\"}}\n", 229),
    std::string_view("400 invalid_content_type: Content-Type must be multipart/form-data with a boundary\n{\"error\":{\"message\":\"Content-Type must be multipart/form-data with a boundary\",\"type\":\"invalid_request_error\",\"code\":\"invalid_content_type\"}}\n", 225),
};

const std::pair<std::string_view, int> kClasses[] = {
    {std::string_view("200", 3), 1314},
    {std::string_view("400 field_too_large: transcription text fields exceed 16384 bytes", 65), 205},
    {std::string_view("400 invalid_audio_input: audio must be WAV, FLAC, MP3, Ogg Vorbis, Ogg Opus, WebM or M4A", 88), 69},
    {std::string_view("400 invalid_audio_input: the model", 34), 88},
    {std::string_view("400 invalid_max_tokens: max_tokens must be between 1 and 512", 60), 189},
    {std::string_view("400 invalid_model: unsupported transcription model", 50), 570},
    {std::string_view("400 invalid_multipart: multipart field is duplicated: file", 58), 56},
    {std::string_view("400 invalid_multipart: multipart field is duplicated: language", 62), 7},
    {std::string_view("400 invalid_multipart: multipart field is duplicated: max_tokens", 64), 7},
    {std::string_view("400 invalid_multipart: multipart field is duplicated: model", 59), 17},
    {std::string_view("400 invalid_multipart: multipart field is duplicated: prompt", 60), 11},
    {std::string_view("400 invalid_multipart: multipart field is duplicated: response_format", 69), 48},
    {std::string_view("400 invalid_multipart: multipart field is duplicated: stream", 60), 22},
    {std::string_view("400 invalid_multipart: multipart field is duplicated: temperature", 65), 13},
    {std::string_view("400 invalid_multipart: multipart field is duplicated: unknown", 61), 2},
    {std::string_view("400 invalid_parameter_type: 'stream' must be true or false", 58), 575},
    {std::string_view("400 invalid_response_format: response_format must be json, text, verbose_json, or diarized_json", 95), 441},
    {std::string_view("400 invalid_response_format: streaming transcription requires json or diarized_json", 83), 252},
    {std::string_view("400 invalid_temperature: transcription supports temperature 0 only", 66), 440},
    {std::string_view("400 invalid_timestamp_granularity: timestamp_granularities[] must be segment or word", 84), 365},
    {std::string_view("400 invalid_transcription_request: the model", 44), 84},
    {std::string_view("400 missing_file: a non-empty audio 'file' is required", 54), 373},
    {std::string_view("400 unsupported_option: timestamp_granularities[] requires verbose_json", 71), 430},
    {std::string_view("400 unsupported_option: transcription logprobs are not supported", 64), 77},
    {std::string_view("499 cancelled: transcription cancelled", 38), 68},
    {std::string_view("500 invalid_transcription_result: transcription sample rate must be positive", 76), 127},
    {std::string_view("500 transcription_failed: the model", 35), 72},
    {std::string_view("raised: the model \"threw\"", 25), 78},
};

constexpr std::uint64_t kGeneratedDigest = 0x7a248da700db59e6ULL;
// clang-format on
