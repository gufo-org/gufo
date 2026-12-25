//! Allocation failures never abort. A global allocator refuses a second live
//! block of 8 MiB or more while armed, so the first large value the parser
//! builds fits and the next one fails; in `ALL` mode it refuses every block.

use gufo_ffi::testing::{OneBigBlock, armed, refuse_all};
use gufo_image_request::{Api, Failure, Host, ImageLora, ImageOptions, Loras, Outcome, Source};

#[global_allocator]
static ALLOCATOR: OneBigBlock = OneBigBlock;

struct Anything;

impl Host for Anything {
    fn serves_model(&mut self, _: &[u8]) -> Outcome<bool> {
        Ok(true)
    }
    fn load_image(&mut self, _: Source, _: &[u8]) -> Outcome<Option<(i32, i32)>> {
        Ok(Some((8, 8)))
    }
    fn accept(&mut self, _: &[u8], _: &[u8], _: &[ImageLora]) -> Outcome<()> {
        Ok(())
    }
}

fn decode(api: Api, content_type: &[u8], body: &[u8], all: bool) -> Outcome<()> {
    let mut options = ImageOptions::default();
    let loras = Loras { names: &[], paths: &[] };
    armed(|| {
        refuse_all(all);
        gufo_image_request::decode(api, content_type, body, &loras, &mut options, &mut Anything)
    })
}

// One test, so no other test arms the allocator meanwhile.
#[test]
fn allocation_failures_do_not_abort() {
    // The second large string fails while the parser builds it, which C++
    // answered as the exception `json::parse` threw.
    let big = "x".repeat(9 << 20);
    let body = format!(r#"{{"prompt":"{big}","user":"{big}"}}"#);
    let rejected = |message: &'static str| Err(Failure::Rejected(400, message.as_bytes().into()));
    let json = |api, body: &str| decode(api, b"", body.as_bytes(), false);
    assert_eq!(json(Api::Generation, &body), rejected("std::bad_alloc"));
    assert_eq!(json(Api::Txt2img, &body), rejected("invalid JSON: std::bad_alloc"));
    // The parsed array is one large block; the adapters reserved for it are
    // a second one.
    let entries = vec!["0"; 600_000].join(",");
    let body = format!(r#"{{"prompt":"p","loras":[{entries}]}}"#);
    assert_eq!(json(Api::Generation, &body), Err(Failure::NoMemory));
    // The multipart parser copies the boundary first.
    let form = b"--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\np\r\n--b--\r\n";
    let content_type = b"multipart/form-data; boundary=b";
    assert_eq!(decode(Api::Edit, content_type, form, true), Err(Failure::MultipartInternal));
}
