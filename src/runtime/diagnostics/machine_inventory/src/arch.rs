//! The RDNA parts Gufo runs on. `src/runtime/hip/arch.hpp` has the same
//! rules for C++; `tests/runtime/diagnostics/machine_inventory_test.cpp`
//! compares the two.

pub const GFX1150: &str = "gfx1150";
pub const GFX1151: &str = "gfx1151";
// RDNA 3 (Phoenix / Hawk Point, Radeon 780M) — a separate family from the
// RDNA 3.5 parts above: a different instruction subset and register file, so
// is_rdna35 must not match it even though target() recognises it.
pub const GFX1103: &str = "gfx1103";

pub fn is_rdna35(arch: &[u8]) -> bool {
    [GFX1150, GFX1151].into_iter().any(|target| arch.starts_with(target.as_bytes()))
}

/// Whether `arch` is the RDNA 3 APU (gfx1103), the other family Gufo runs on.
pub fn is_rdna3(arch: &[u8]) -> bool {
    arch.starts_with(GFX1103.as_bytes())
}

/// The target `arch` names, without its feature flags.
pub(crate) fn target(arch: &[u8]) -> Option<&'static str> {
    [GFX1150, GFX1151, GFX1103].into_iter().find(|target| arch.starts_with(target.as_bytes()))
}

/// The target of a PCI id, for when HIP does not report the card.
pub fn pci_target(pci_id: &[u8]) -> Option<&'static str> {
    let has = |id: &[u8]| pci_id.windows(id.len()).any(|part| part == id);
    if has(b"1002:150e") {
        return Some(GFX1150);
    }
    if has(b"1002:1900") {
        return Some(GFX1103);
    }
    [b"1002:1586", b"1002:1587", b"1002:1588"].into_iter().any(|id| has(id)).then_some(GFX1151)
}

/// Strix Halo always has LPDDR5X. Strix Point ships with DDR5 or LPDDR5X, so
/// the part does not tell. The RDNA 3 APU borrows ordinary system memory
/// through the GTT instead of a unified pool.
pub fn memory_type(target: &str) -> &'static str {
    if target == GFX1151 {
        "LPDDR5X (Unified)"
    } else if target == GFX1103 {
        "Shared System Memory (GTT)"
    } else {
        "Unified"
    }
}

/// What a machine with `arch` is called. The CPU model comes first, then the
/// GPU name; without either it is the GPU target alone.
pub fn product(arch: &[u8], gpu_name: &[u8], cpu_model: &[u8]) -> &'static str {
    match target(arch) {
        Some(GFX1151) => {
            let named = |name: &[u8]| contains_word(gpu_name, name);
            match model_number(cpu_model, b"Ryzen AI Max") {
                300..400 => STRIX_HALO,
                400..500 => GORGON_HALO,
                _ if named(b"Radeon 8060S") || named(b"Radeon 8050S") => STRIX_HALO,
                _ if named(b"Radeon 8065S") => GORGON_HALO,
                _ => "AMD RDNA 3.5 GPU (gfx1151)",
            }
        }
        // Radeon 780M ships in both Phoenix (Ryzen 7040) and Hawk Point
        // (Ryzen 8040); the GPU name alone does not tell them apart.
        Some(GFX1103) => "AMD RDNA 3 GPU (gfx1103, Radeon 780M)",
        // Radeon 890M and 880M ship in both, so the GPU name settles nothing.
        Some(_) => match model_number(cpu_model, b"Ryzen AI 9") {
            360..380 => "AMD Strix Point GPU (gfx1150, Radeon 890M/880M)",
            460..480 => "AMD Gorgon Point GPU (gfx1150, Radeon 890M/880M)",
            _ => "AMD RDNA 3.5 GPU (gfx1150)",
        },
        None => "unsupported AMD GPU",
    }
}

const STRIX_HALO: &str = "AMD Strix Halo GPU (gfx1151, Radeon 8060S/8050S)";
const GORGON_HALO: &str = "AMD Gorgon Halo GPU (gfx1151, Radeon 8065S)";

fn is_word(byte: Option<&u8>) -> bool {
    byte.is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
}

/// What follows `word` at the start of `text`, whatever its case.
fn after<'a>(text: &'a [u8], word: &[u8]) -> Option<&'a [u8]> {
    let (start, rest) = text.split_at_checked(word.len())?;
    start.eq_ignore_ascii_case(word).then_some(rest)
}

/// The rests of `text` that begin at the start of a word.
fn word_starts(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    (0..text.len())
        .filter(|&start| start == 0 || !is_word(text.get(start - 1)))
        .map(|start| &text[start..])
}

fn contains_word(text: &[u8], word: &[u8]) -> bool {
    word_starts(text).any(|rest| after(rest, word).is_some_and(|rest| !is_word(rest.first())))
}

/// The three-digit model number behind `series`, such as 395 in "Ryzen AI
/// Max+ PRO 395"; 0 without one.
fn model_number(cpu_model: &[u8], series: &[u8]) -> u32 {
    word_starts(cpu_model)
        .find_map(|rest| {
            let mut rest = after(rest, series)?;
            rest = after(rest, b"+").unwrap_or(rest);
            rest = after(rest, b" ")?;
            for optional in [&b"PRO "[..], b"HX ", b"PRO "] {
                rest = after(rest, optional).unwrap_or(rest);
            }
            let (digits, rest) = rest.split_at_checked(3)?;
            if is_word(rest.first()) || !digits.iter().all(u8::is_ascii_digit) {
                return None;
            }
            Some(digits.iter().fold(0, |number, digit| number * 10 + u32::from(digit - b'0')))
        })
        .unwrap_or(0)
}
