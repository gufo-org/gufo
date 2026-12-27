//! A1111's `/sdapi/v1/*`, with the replies of stable-diffusion.cpp.

use crate::app::Call;
use crate::host::{Host, Raised};
use crate::json::{self, Json};
use crate::painter::{Asked, Fault, Image, Painter, unknown};
use crate::reply::Answer;
use gufo_image_request::Api;
use gufo_image_service::{Failure, shortest};
use gufo_json::{Limits, Numbers, Value, ValueError, dump, parse_value};

/// Requested samplers and schedulers have no equivalent and are ignored:
/// Qwen-Image samples the flow-matching schedule with Euler steps.
const SAMPLER: &[u8] = b"Euler";
const PREFIX: &str = "/sdapi/v1/";

fn reply(status: u16, body: Result<Vec<u8>, Raised>) -> Result<Answer, Raised> {
    let headers = vec![("Content-Type", b"application/json".to_vec())];
    Ok(Answer { status, headers, ..Answer::ok(body?) })
}

/// stable-diffusion.cpp's error shape, not A1111's `detail` or the `OpenAI`
/// envelope.
fn error(status: u16, message: &[u8]) -> Result<Answer, Raised> {
    reply(status, json::object(|o| _ = o.key("error").string(message)))
}

fn list(items: impl FnOnce(&mut Json)) -> Result<Answer, Raised> {
    let mut json = Json::default();
    json.array(items);
    reply(200, json.into_bytes())
}

/// A float as the double its shortest text spells, so 0.8 reads 0.8.
fn decimal(value: f32) -> f64 {
    shortest(value).parse().unwrap_or_else(|_| f64::from(value))
}

/// Writes a number, or null without one.
fn optional(json: &mut Json, value: Option<f64>) {
    match value {
        Some(value) => json.number(value),
        None => json.raw(b"null"),
    };
}

/// What a request was generated with, as far as it is known.
struct Applied<'a> {
    asked: &'a Asked,
    model: &'a [u8],
    img2img: bool,
    /// `None` when the runner does not report the value it chose.
    guidance_scale: Option<f32>,
    /// `None` below full strength when the request names none.
    steps: Option<i32>,
}

impl Applied<'_> {
    /// A1111's `infotext` of an image.
    fn text(&self, json: &mut Json, image: &Image) {
        let asked = self.asked;
        let negative = &asked.negative_prompt[..];
        let negative: [&[u8]; 3] =
            if negative.is_empty() { [b""; 3] } else { [b"Negative prompt: ", negative, b"\n"] };
        let steps = self.steps.map(|steps| format!("Steps: {steps}, ")).unwrap_or_default();
        let scale = self.guidance_scale.map(|scale| format!("CFG scale: {}, ", shortest(scale)));
        let scale = scale.unwrap_or_default();
        let size = format!("Seed: {}, Size: {}x{}, Model: ", image.seed, asked.width, asked.height);
        let strength = format!(", Denoising strength: {}", asked.strength);
        let strength = if self.img2img { strength.as_bytes() } else { b"" };
        let head = [&asked.prompt[..], b"\n"].into_iter().chain(negative);
        json.strings(head.chain([
            steps.as_bytes(),
            b"Sampler: ",
            SAMPLER,
            b", ",
            scale.as_bytes(),
            size.as_bytes(),
            self.model,
            strength,
            b", Version: gufo",
        ]));
    }

    /// stable-diffusion.cpp's `prepare_info_field`: an A1111 `info` object.
    fn info(&self, images: &[Image]) -> Result<Vec<u8>, Raised> {
        let asked = self.asked;
        let seed = |json: &mut Json, image: &Image| {
            json.raw(image.seed.to_string().as_bytes());
        };
        json::object(|o| {
            o.key("prompt").string(&asked.prompt);
            o.key("negative_prompt").string(&asked.negative_prompt);
            if let Some(first) = images.first() {
                seed(o.key("seed"), first);
            }
            optional(o.key("cfg_scale"), self.guidance_scale.map(decimal));
            o.key("width").number(f64::from(asked.width));
            o.key("height").number(f64::from(asked.height));
            optional(o.key("steps"), self.steps.map(f64::from));
            o.key("sampler_name").string(SAMPLER);
            o.key("version").string(b"gufo");
            if self.img2img {
                o.key("denoising_strength").number(asked.strength);
            }
            o.key("infotexts").array(|all| {
                for image in images {
                    self.text(all, image);
                }
            });
            o.key("all_prompts").array(|all| {
                for _ in images {
                    all.string(&asked.prompt);
                }
            });
            o.key("all_negative_prompts").array(|all| {
                for _ in images {
                    all.string(&asked.negative_prompt);
                }
            });
            o.key("all_seeds").array(|all| images.iter().for_each(|image| seed(all, image)));
            o.key("generation_info").array(|all| {
                for image in images {
                    all.object(|detail| {
                        seed(detail.key("seed"), image);
                        detail.key("steps_run").number(f64::from(image.metrics.steps));
                        detail.key("loras").array(|loras| {
                            for (name, scale) in &asked.loras {
                                loras.object(|item| {
                                    item.key("name").string(name);
                                    item.key("multiplier").number(decimal(*scale));
                                });
                            }
                        });
                        detail.key("total_ms").number(image.metrics.total_ms);
                    });
                }
            });
        })
    }
}

fn parse(text: &[u8]) -> Result<Value, Vec<u8>> {
    parse_value(text, Limits::NONE).map_err(|error| match error {
        ValueError::Rejected(reason) => [b"JSON parse error: ", reason.as_bytes()].concat(),
        ValueError::NoMemory => b"std::bad_alloc".to_vec(),
        ValueError::TooLarge | ValueError::Internal => b"JSON parser failed".to_vec(),
    })
}

fn generate(
    host: &Host,
    call: &Call<'_>,
    painter: Painter<'_>,
    img2img: bool,
) -> Result<Answer, Raised> {
    let (api, mode) = if img2img { (Api::Img2img, "img2img") } else { (Api::Txt2img, "txt2img") };
    let (asked, images) = match painter.paint(host, api, mode, call) {
        Ok(painted) => painted,
        Err(Fault::Rejected(status, message)) => return error(status, &message),
        Err(Fault::Image(failure)) => {
            return match failure {
                Failure::Invalid(message) => error(400, &message),
                Failure::NoGpuMemory(message) => error(503, &message),
                // This error shape has no code, so `status` tells the loss from
                // a request that does not fit, as in the answer of /health.
                Failure::DeviceLost => {
                    let body = json::object(|o| {
                        o.key("status").string(b"device_lost");
                        o.key("error").string(host.device_lost_message());
                    });
                    reply(503, body)
                }
                Failure::Cancelled => error(499, crate::images::CANCELLED),
                Failure::Failed(message) => error(500, &message),
                Failure::Unknown => Err(unknown()),
            };
        }
    };
    let first = images.first().map(|image| image.metrics);
    let full = asked.strength >= 1.0;
    let applied = Applied {
        model: &painter.service.names().primary,
        img2img,
        guidance_scale: asked.guidance_scale.or(first.and_then(|made| made.guidance_scale)),
        steps: match asked.steps {
            0 => first.filter(|_| full).map(|made| made.steps),
            steps => Some(steps),
        },
        asked: &asked,
    };
    // The decoder accepted the body, so this repeats a parse that worked.
    let parameters = match parse(call.body).map(|body| dump(&body, Numbers::Canonical)) {
        Ok(Ok(text)) => text,
        Ok(Err(_)) => return error(500, b"std::bad_alloc"),
        Err(message) => return error(500, &message),
    };
    let info = applied.info(&images)?;
    let encoded: usize = images.iter().map(|image| image.png.len().div_ceil(3) * 4 + 8).sum();
    let mut body = Json::default();
    body.reserve(encoded + parameters.len() + info.len() + 64);
    body.object(|o| {
        o.key("images").array(|all| {
            for image in &images {
                all.base64_bytes(&image.png);
            }
        });
        o.key("parameters").raw(parameters.as_bytes());
        // Not a mistake: A1111 sends `info` as a JSON string.
        o.key("info").string(&info);
    });
    reply(200, body.into_bytes())
}

fn options(call: &Call<'_>, painter: Painter<'_>) -> Result<Answer, Raised> {
    let names = painter.service.names();
    if call.method != "POST" {
        return reply(
            200,
            json::object(|o| {
                o.key("samples_format").string(b"png");
                o.key("sd_model_checkpoint").string(&names.primary);
            }),
        );
    }
    // Clients select the loaded checkpoint here; other settings are fixed.
    let body = match parse(call.body) {
        Ok(Value::Object(body)) => body,
        Ok(_) => return error(400, b"request body must be a JSON object"),
        Err(message) => return error(400, &[b"invalid JSON: ", &message[..]].concat()),
    };
    match body.get("sd_model_checkpoint") {
        None | Some(Value::Null) => reply(200, Ok(b"null".to_vec())),
        Some(Value::String(name)) if names.serves(name.as_bytes()) => {
            reply(200, Ok(b"null".to_vec()))
        }
        Some(_) => {
            let known = b"sd_model_checkpoint must name the loaded model ";
            error(400, &[known, &names.primary[..]].concat())
        }
    }
}

/// No previews or step progress: the job count shows whether generation is
/// running, so clients that wait for an idle server do not wait forever.
fn progress(painter: Painter<'_>) -> Result<Answer, Raised> {
    reply(
        200,
        json::object(|o| {
            o.key("progress").count(0).key("eta_relative").count(0);
            o.key("state").object(|state| {
                state.key("skipped").bool(false).key("interrupted").bool(false);
                state.key("job").string(b"").key("job_count").count(painter.service.pending());
                state.key("job_no").count(0).key("job_timestamp").string(b"0");
                state.key("sampling_step").count(0).key("sampling_steps").count(0);
            });
            o.key("current_image").raw(b"null").key("textinfo").raw(b"null");
        }),
    )
}

fn loras(painter: Painter<'_>) -> Result<Answer, Raised> {
    let service = painter.service;
    let active = painter.active_adapters()?;
    let scale = |scales: &[(Vec<u8>, f32)], name: &[u8]| {
        scales.iter().find(|(other, _)| other == name).map(|(_, scale)| decimal(*scale))
    };
    list(|all| {
        let adapters = service.adapters().iter().zip(service.adapter_infos());
        for ((adapter, info), listing) in adapters.zip(service.listings()) {
            let name = &adapter.name[..];
            all.object(|item| {
                item.key("name").string(name).key("alias").string(name);
                item.key("path").string(&listing.path);
                item.key("display_path").string(&listing.display_path);
                item.key("metadata").object(|metadata| {
                    let rank = format!("{}-{}", info.min_rank, info.max_rank);
                    metadata.key("format").string(&info.format);
                    metadata.key("targets").count(info.targets);
                    metadata.key("rank").string(rank.as_bytes());
                });
                optional(item.key("default_scale"), scale(service.default_adapters(), name));
                optional(item.key("active_scale"), scale(&active, name));
            });
        }
    })
}

pub fn sdapi(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    let Some(painter) = host.images() else {
        return Err(Raised(Vec::new()));
    };
    let requires =
        |methods: &str| error(405, format!("{} requires {methods}", call.path).as_bytes());
    let (get, post) = (call.method == "GET", call.method == "POST");
    let route = call.path.strip_prefix(PREFIX).unwrap_or_default();
    match route {
        "txt2img" | "img2img" if post => {
            return generate(host, call, painter, route == "img2img");
        }
        "txt2img" | "img2img" => return requires("POST"),
        "options" if get || post => return options(call, painter),
        "options" => return requires("GET or POST"),
        "loras"
        | "sd-models"
        | "samplers"
        | "schedulers"
        | "upscalers"
        | "latent-upscale-modes"
        | "progress"
            if !get =>
        {
            return requires("GET");
        }
        _ => {}
    }
    let model = &painter.service.names().primary;
    match route {
        "loras" => loras(painter),
        "progress" => progress(painter),
        "latent-upscale-modes" => list(|_| {}),
        "sd-models" => list(|all| {
            all.object(|item| {
                item.key("title").string(model).key("model_name").string(model);
                item.key("filename").string(model).key("hash").raw(b"null");
                item.key("sha256").raw(b"null").key("config").raw(b"null");
            });
        }),
        "samplers" => list(|all| {
            all.object(|item| {
                item.key("name").string(SAMPLER);
                item.key("aliases").array(|names| {
                    names.string(b"euler").string(b"k_euler");
                });
                item.key("options").object(|_| {});
            });
        }),
        "schedulers" => list(|all| {
            all.object(|item| {
                item.key("name").string(b"default").key("label").string(b"Default");
            });
        }),
        // Highres fix is unsupported; "None" is the only choice.
        "upscalers" => list(|all| {
            all.object(|item| {
                item.key("name").string(b"None").key("model_name").raw(b"null");
                item.key("model_path").raw(b"null").key("model_url").raw(b"null");
                item.key("scale").count(4);
            });
        }),
        _ => error(404, format!("no sdapi route for {}", call.path).as_bytes()),
    }
}
