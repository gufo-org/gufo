// A completed job as the frozen copy of the C++ video job service stored it
// once, before that copy was retired. Keep it unchanged: the Rust service
// must still recover stores the C++ service wrote.
// clang-format off
const std::tuple<std::string_view, std::string_view, std::string_view> kCppStore[] = {
    {"dir", "video_000000000000000000000001", std::string_view("", 0)},
    {"file", "video_000000000000000000000001/first_frame.img", std::string_view("first", 5)},
    {"file", "video_000000000000000000000001/job.json", std::string_view("{\"schema\":\"gufo.video-job.v2\",\"id\":\"video_000000000000000000000001\",\"status\":\"completed\",\"progress\":100,\"created_at\":1700000000,\"completed_at\":1700000000,\"expires_at\":1700000060,\"model\":\"minimax-h3\",\"size\":\"512x512\",\"seconds\":\"1\",\"output_format\":\"mp4\",\"error\":null,\"keyframes\":{\"first_frame\":{\"file\":\"first_frame.img\",\"sha256\":\"a7937b64b8caa58f03721bb6bacf5c78cb235febe0e70b1b84cd99541461a08e\"}}}\n", 397)},
    {"file", "video_000000000000000000000001/output.mp4", std::string_view("mp4 of A red fox", 16)},
    {"file", "video_000000000000000000000001/parameters.json", std::string_view("{\n  \"schema\": \"gufo.minimax-h3-text-generation.v1\",\n  \"backend\": \"rocm-hip-gfx1151\",\n  \"precision\": \"bf16-f32\",\n  \"model_repository\": \"MiniMaxAI/MiniMax-H3\",\n  \"model_revision\": \"42ed227ee7df40d41602854ae760620d6eb651fe\",\n  \"reference_repository\": \"antirez/h3.c\",\n  \"reference_revision\": \"8974cc055ea9c02fcd14cc27dfda3e1027c05153\",\n  \"preset\": \"fast-384\",\n  \"prompt_sha256\": \"86cc9e3458fc8cf340d5e0c0292f0c028b284ec05065416f289251e0326f0d6b\",\n  \"seed\": 7,\n  \"internal_width\": 384,\n  \"internal_height\": 384,\n  \"output_width\": 512,\n  \"output_height\": 512,\n  \"fps\": 24,\n  \"frames\": 22,\n  \"evaluations\": 19,\n  \"active_blocks\": 45,\n  \"reuse_interval\": 2,\n  \"attention_kernel\": \"row_parallel\",\n  \"token_reduction\": false,\n  \"decode_audio\": true,\n  \"mux\": true,\n  \"selected_frames\": []\n}\n", 781)},
    {"file", "video_000000000000000000000001/telemetry.json", std::string_view("{\"schema\":\"test\",\"forward_ms\":[1.5]}", 36)},
};
// clang-format on
