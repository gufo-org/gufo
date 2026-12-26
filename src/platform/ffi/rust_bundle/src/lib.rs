//! The single static library that C++ links. Two Rust static libraries in one
//! binary would each carry their own standard library, so every component
//! crate is linked here instead. `program.rs` holds the program's `main`.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod program;

// Linking a component keeps its `#[unsafe(no_mangle)]` C functions in the
// static library; an unused dependency would not be linked at all.
extern crate gufo_api;
extern crate gufo_audio;
extern crate gufo_audio_decode;
extern crate gufo_base64;
extern crate gufo_cache_manifest;
extern crate gufo_chat_request;
extern crate gufo_chat_response;
extern crate gufo_cli;
extern crate gufo_crypto;
extern crate gufo_decision;
extern crate gufo_embed;
#[cfg(feature = "test-interface")]
extern crate gufo_eval_client_testing;
extern crate gufo_extension_manager;
extern crate gufo_generation_parse;
extern crate gufo_gguf;
extern crate gufo_gzip;
extern crate gufo_http_client;
extern crate gufo_http_server;
extern crate gufo_image_service;
extern crate gufo_jpeg_decode;
extern crate gufo_json;
extern crate gufo_json_schema;
extern crate gufo_logit_sampler;
extern crate gufo_machine_inventory;
extern crate gufo_media_service;
extern crate gufo_media_url;
extern crate gufo_metrics;
extern crate gufo_model_record;
extern crate gufo_png;
extern crate gufo_safetensors;
extern crate gufo_serve_host;
extern crate gufo_text_backend;
extern crate gufo_text_launch;
extern crate gufo_text_scheduler;
extern crate gufo_tokenizer_json;
extern crate gufo_tp_pair;
extern crate gufo_tp_wire;
extern crate gufo_video_jobs;
extern crate gufo_video_parameters;
extern crate gufo_video_request;
