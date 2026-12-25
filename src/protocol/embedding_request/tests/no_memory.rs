//! Client-sized allocations fail without aborting. A global allocator refuses
//! a second live block of 8 MiB or more while armed, so the first large value
//! the parser builds fits and the next one fails.

use gufo_embedding_request::{
    Failure, GufoEmbeddingOptions, GufoEmbeddingPart, Host, Outcome, decode,
};
use gufo_ffi::testing::{OneBigBlock, armed};

#[global_allocator]
static ALLOCATOR: OneBigBlock = OneBigBlock;

struct Server;

impl Host for Server {
    fn serves_model(&mut self, _: &str) -> Outcome<bool> {
        Ok(true)
    }
    fn prompt(&mut self, _: &[u8]) -> Outcome<Option<Vec<u8>>> {
        Ok(None)
    }
    fn input(&mut self) -> Outcome<()> {
        Ok(())
    }
    fn part(&mut self, _: GufoEmbeddingPart, _: &[u8]) -> Outcome<()> {
        Ok(())
    }
}

fn failure(body: &[u8]) -> Failure {
    armed(|| decode(body, b"", GufoEmbeddingOptions::default(), &mut Server)).unwrap_err()
}

// One test, so no other test arms the allocator meanwhile.
#[test]
fn large_bodies_fail_without_aborting() {
    // The second large string fails while the parser builds it, which C++
    // answered as the exception `json::parse` threw.
    let big = "x".repeat(9 << 20);
    let body = format!(r#"{{"input":["{big}","{big}"]}}"#);
    let Failure::Rejected(rejection) = failure(body.as_bytes()) else { panic!("not rejected") };
    assert_eq!((rejection.status, rejection.code), (400, "parse_error"));
    assert_eq!(rejection.message, "std::bad_alloc");
    // The parsed content array is one large block; the parts that borrow
    // from it need a second.
    let part = r#"{"type":"text","text":"a"},"#;
    let mut body = String::from(r#"{"input":[{"content":["#);
    body.push_str(&part.repeat(400_000));
    body.pop();
    body.push_str("]}]}");
    assert!(matches!(failure(body.as_bytes()), Failure::NoMemory));
}
