//! Speech segments of streamed text. Boundaries depend on the text, not on
//! how it arrives: a Latin mark waits for the whitespace after it, so a
//! decimal point does not split. Splitting is opt-in, because it changes the
//! future context the model sees.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Granularity {
    None,
    Sentence,
    Clause,
}

const SENTENCE_MARKS: [&str; 4] = ["。", "！", "？", "।"];
const CLAUSE_MARKS: [&str; 4] = ["，", "；", "：", "،"];

/// Text waiting for a boundary. Each byte is scanned once: only the last two
/// bytes can still begin a boundary that more text completes (a Latin mark
/// before its whitespace, or a split multibyte mark), so a scan resumes there.
#[derive(Debug, Default)]
pub struct Segmenter {
    pending: Vec<u8>,
    scanned: usize,
}

impl Segmenter {
    pub fn push(&mut self, text: &[u8]) {
        self.pending.extend_from_slice(text);
    }

    /// Removes the complete segments; `flush` also takes the remainder.
    pub fn take(&mut self, granularity: Granularity, flush: bool) -> Vec<Vec<u8>> {
        let mut segments = Vec::new();
        if granularity != Granularity::None {
            let text = &self.pending;
            let mut start = 0;
            let mut i = self.scanned;
            while i < text.len() {
                match boundary(text, i, granularity == Granularity::Clause) {
                    Some(end) => {
                        segments.push(text[start..end].to_vec());
                        start = end;
                        i = end;
                    }
                    None => i += 1,
                }
            }
            self.pending.drain(..start);
        }
        if flush && !self.pending.is_empty() {
            segments.push(std::mem::take(&mut self.pending));
        }
        self.scanned = self.pending.len().saturating_sub(2);
        segments
    }
}

/// The end of a segment whose boundary starts at `i`.
fn boundary(text: &[u8], i: usize, clause: bool) -> Option<usize> {
    let c = text[i];
    if c == b'\n' {
        return Some(i + 1);
    }
    let latin = matches!(c, b'.' | b'!' | b'?') || (clause && matches!(c, b',' | b';' | b':'));
    if latin && matches!(text.get(i + 1), Some(b' ' | b'\n' | b'\t')) {
        return Some(i + 1);
    }
    let marks = if clause { &CLAUSE_MARKS[..] } else { &[] };
    SENTENCE_MARKS
        .iter()
        .chain(marks)
        .find(|mark| text[i..].starts_with(mark.as_bytes()))
        .map(|mark| i + mark.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(parts: &[&[u8]], granularity: Granularity) -> Vec<String> {
        let mut segmenter = Segmenter::default();
        let mut out = Vec::new();
        for (n, part) in parts.iter().enumerate() {
            segmenter.push(part);
            out.extend(segmenter.take(granularity, n + 1 == parts.len()));
        }
        out.into_iter()
            .map(|s| String::from_utf8(s).unwrap())
            .collect()
    }

    const TEXT: &str = "Value 3.14 is fine. Next phrase! Then 中文。";

    #[test]
    fn sentences_ignore_decimal_points_and_split_points() {
        let expected = ["Value 3.14 is fine.", " Next phrase!", " Then 中文。"];
        assert_eq!(run(&[TEXT.as_bytes()], Granularity::Sentence), expected);
        let bytes = TEXT.as_bytes();
        for split in 0..=bytes.len() {
            let parts = [&bytes[..split], &bytes[split..]];
            assert_eq!(
                run(&parts, Granularity::Sentence),
                expected,
                "split {split}"
            );
        }
        let singles: Vec<&[u8]> = bytes.chunks(1).collect();
        assert_eq!(run(&singles, Granularity::Sentence), expected);
    }

    #[test]
    fn granularities() {
        let text = "a, b; c: d. e\nf，g।h";
        assert_eq!(run(&[text.as_bytes()], Granularity::None), [text]);
        assert_eq!(
            run(&[text.as_bytes()], Granularity::Sentence),
            ["a, b; c: d.", " e\n", "f，g।", "h"]
        );
        assert_eq!(
            run(&[text.as_bytes()], Granularity::Clause),
            ["a,", " b;", " c:", " d.", " e\n", "f，", "g।", "h"]
        );
    }

    #[test]
    fn every_mark_splits_the_same_one_byte_at_a_time() {
        let text = "a。b！c？d।e，f；g：h،i. j";
        for (granularity, count) in [(Granularity::Sentence, 6), (Granularity::Clause, 10)] {
            let singles: Vec<&[u8]> = text.as_bytes().chunks(1).collect();
            let whole = run(&[text.as_bytes()], granularity);
            assert_eq!(run(&singles, granularity), whole);
            assert_eq!(whole.len(), count, "{whole:?}");
        }
    }

    #[test]
    fn a_trailing_mark_waits_for_more_text() {
        let mut segmenter = Segmenter::default();
        segmenter.push(b"Hi.");
        assert!(segmenter.take(Granularity::Sentence, false).is_empty());
        segmenter.push(b" there");
        assert_eq!(
            segmenter.take(Granularity::Sentence, false),
            [b"Hi.".to_vec()]
        );
        assert_eq!(
            segmenter.take(Granularity::Sentence, true),
            [b" there".to_vec()]
        );
        assert!(segmenter.take(Granularity::Sentence, true).is_empty());
    }
}
