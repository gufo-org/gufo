//! Allocation failures never abort. A global allocator refuses a second live
//! block of 8 MiB or more while armed, so the first large value the parser
//! builds fits and the next one fails; in `ALL` mode it refuses every block.

use gufo_ffi::testing::{OneBigBlock, armed, refuse_all};
use gufo_video_request::{Accepted, Failure, Host, Outcome};

#[global_allocator]
static ALLOCATOR: OneBigBlock = OneBigBlock;

/// Accepts everything; may refuse every allocation after the parse.
struct Anything {
    refuse_after_parse: bool,
}

impl Host for Anything {
    fn is_alias(&mut self, _: &[u8]) -> Outcome<bool> {
        if self.refuse_after_parse {
            refuse_all(true);
        }
        Ok(false)
    }
    fn duration_frames(&mut self, _: &[u8]) -> Outcome<Result<i32, Vec<u8>>> {
        Ok(Ok(22))
    }
    fn accept(&mut self, _: &Accepted<'_>) -> Outcome<()> {
        Ok(())
    }
}

fn decode(content_type: &[u8], body: &[u8], all: bool, refuse_after_parse: bool) -> Outcome<()> {
    armed(|| {
        refuse_all(all);
        gufo_video_request::decode(content_type, body, &mut Anything { refuse_after_parse })
    })
}

// One test, so no other test arms the allocator meanwhile.
#[test]
fn allocation_failures_do_not_abort() {
    let rejected =
        |code, message: &'static str| Err(Failure::Rejected(400, code, message.as_bytes().into()));
    // The second large string fails while the parser builds it, which C++
    // caught as the exception `json::parse` threw.
    let big = "x".repeat(9 << 20);
    let body = format!(r#"{{"model":"{big}","prompt":"{big}"}}"#);
    assert_eq!(
        decode(b"", body.as_bytes(), false, false),
        rejected("parse_error", "request body must be valid JSON")
    );
    // The same in the multipart `gufo` field.
    let form =
        format!("--b\r\nContent-Disposition: form-data; name=\"gufo\"\r\n\r\n{body}\r\n--b--\r\n");
    let content_type = b"multipart/form-data; boundary=b";
    assert_eq!(
        decode(content_type, form.as_bytes(), false, false),
        rejected("invalid_multipart_form", "multipart 'gufo' field must contain valid JSON")
    );
    // The multipart parser copies each field name.
    let form = b"--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\np\r\n--b--\r\n";
    assert_eq!(decode(content_type, form, true, false), Err(Failure::MultipartInternal));
    // After the parse, writing numeric seconds fails.
    let body = br#"{"model":"minimax-h3","prompt":"p","seconds":5}"#;
    assert_eq!(decode(b"", body, false, true), Err(Failure::NoMemory));
}
