//! A text file's bytes as text, whatever it was saved as: UTF-8 (with or
//! without a byte order mark), UTF-16, or, for older files, Windows-1252
//! (Stata and SAS files from Western Europe) or GBK (from China).

use encoding_rs::{Encoding, GBK, UTF_16BE, UTF_16LE, WINDOWS_1252};

/// The text, and the name of the encoding it was read as when not UTF-8.
pub fn decode(bytes: &[u8]) -> (String, Option<&'static str>) {
    if let Some((enc, bom)) = Encoding::for_bom(bytes) {
        let (text, _) = enc.decode_without_bom_handling(&bytes[bom..]);
        return (text.into_owned(), (enc != encoding_rs::UTF_8).then(|| enc.name()));
    }
    // UTF-16 without a mark: every other byte of ASCII text is zero (and valid UTF-8 too).
    let sample = &bytes[..bytes.len().min(4096)];
    let zeros = |odd: usize| sample.iter().skip(odd).step_by(2).filter(|b| **b == 0).count();
    let half = sample.len() / 2;
    if half >= 8 {
        if zeros(1) * 10 > half * 6 && zeros(0) * 10 < half {
            return (UTF_16LE.decode_without_bom_handling(bytes).0.into_owned(), Some(UTF_16LE.name()));
        }
        if zeros(0) * 10 > half * 6 && zeros(1) * 10 < half {
            return (UTF_16BE.decode_without_bom_handling(bytes).0.into_owned(), Some(UTF_16BE.name()));
        }
    }
    if let Ok(s) = std::str::from_utf8(bytes) {
        return (s.to_string(), None);
    }
    // GBK writes each Chinese character as two high bytes, the second from 0xA1
    // in nearly all text; Windows-1252 writes an accented letter as one high
    // byte, mostly among ASCII letters.
    let (mut paired, mut lone) = (0usize, 0usize);
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= 0x81 {
            if i + 1 < bytes.len() && bytes[i + 1] >= 0xA1 && b <= 0xFE {
                paired += 1;
                i += 2;
                continue;
            }
            lone += 1;
        }
        i += 1;
    }
    let enc = if paired > lone * 3 { GBK } else { WINDOWS_1252 };
    (enc.decode_without_bom_handling(bytes).0.into_owned(), Some(enc.name()))
}

#[cfg(test)]
mod tests {
    use super::decode;

    #[test]
    fn encodings() {
        assert_eq!(decode(b"\xEF\xBB\xBFuse data\n"), ("use data\n".to_string(), None));
        assert_eq!(decode("use data\n".as_bytes()), ("use data\n".to_string(), None));
        let utf16: Vec<u8> = [0xFF, 0xFE].into_iter().chain("gen x = 1\n".encode_utf16().flat_map(|u| u.to_le_bytes())).collect();
        assert_eq!(decode(&utf16), ("gen x = 1\n".to_string(), Some("UTF-16LE")));
        let bare: Vec<u8> = "gen x = 1\nreg y x\n".encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
        assert_eq!(decode(&bare).0, "gen x = 1\nreg y x\n");
        // "* Données de l'enquête" as Windows-1252.
        assert_eq!(decode(b"* Donn\xE9es de l'enqu\xEAte\n"), ("* Données de l'enquête\n".to_string(), Some("windows-1252")));
        // "* 数据清理" as GBK.
        assert_eq!(decode(b"* \xCA\xFD\xBE\xDD\xC7\xE5\xC0\xED\n"), ("* 数据清理\n".to_string(), Some("GBK")));
    }
}
