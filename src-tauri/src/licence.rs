//! frds Pro licence keys.
//!
//! A key is `frds-pro-1.<payload>.<signature>`, both base64url: the payload
//! is JSON naming the holder, signed with an Ed25519 key that only the
//! publisher holds (scripts/pro-licence.mjs issues keys). frds checks the
//! signature offline against the public key below; nothing goes over the
//! network. Plugins whose id starts with `frds.pro.` load only with a valid
//! key.
//!
//! The Pro plugins ship as readable JavaScript, so the key is proof of a
//! licence, not a lock: the licence terms protect Pro, not secrecy.

use base64::Engine as _;
use serde::{Deserialize, Serialize};

/// The publisher's public key.
pub const PUBLIC_KEY: [u8; 32] = [
    0xa9, 0x6b, 0x58, 0x07, 0xc9, 0x20, 0x24, 0xd3, 0x76, 0x32, 0x92, 0xe6, 0x6c, 0xf7, 0x78, 0x3c, 0xe7, 0xa6, 0x8f, 0x9b,
    0xfb, 0x17, 0x3b, 0x4a, 0x1d, 0x83, 0x32, 0x5b, 0xf6, 0xce, 0xb9, 0x48,
];

/// Plugins with ids starting with this need a licence.
pub const PRO_PREFIX: &str = "frds.pro.";

const PREFIX: &str = "frds-pro-1.";

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Licence {
    pub id: String,
    pub name: String,
    pub issued: String,
    /// The last day the licence holds, as YYYY-MM-DD; none for no end.
    pub expires: Option<String>,
    /// A subscription bought through Polar, which holds while it is paid for.
    #[serde(default)]
    pub subscription: bool,
}

/// Whether a key is one frds signed itself (as against one from Polar).
pub fn is_signed(text: &str) -> bool {
    text.trim().starts_with(PREFIX)
}

#[derive(Debug, PartialEq)]
pub enum Invalid {
    /// Not a key at all, or damaged.
    Malformed,
    /// Well formed but not signed by the publisher.
    Signature,
    /// Signed, but past its last day.
    Expired(String),
    /// A subscription key that no longer holds on this computer: the subscription ended, or
    /// the computer was removed from the key.
    Revoked,
    /// A subscription key not checked with Polar for this many days.
    Unchecked(u64),
    /// A subscription key last checked on a date after this computer's clock.
    ClockBehind,
}

/// The licence a key grants, checked against `keys` (the publisher's public
/// key, and in development builds a test key) on day `today` (days since
/// 1970-01-01).
pub fn verify(text: &str, keys: &[[u8; 32]], today: i64) -> Result<Licence, Invalid> {
    let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
    let rest = text.trim().strip_prefix(PREFIX).ok_or(Invalid::Malformed)?;
    let (payload, signature) = rest.split_once('.').ok_or(Invalid::Malformed)?;
    let payload = b64.decode(payload).map_err(|_| Invalid::Malformed)?;
    let signature = b64.decode(signature).map_err(|_| Invalid::Malformed)?;
    let signed = keys
        .iter()
        .any(|k| ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, k).verify(&payload, &signature).is_ok());
    if !signed {
        return Err(Invalid::Signature);
    }
    let licence: Licence = serde_json::from_slice(&payload).map_err(|_| Invalid::Malformed)?;
    if let Some(last) = &licence.expires {
        let day = day_number(last).ok_or(Invalid::Malformed)?;
        // The last day holds until it has ended wherever the holder is, up to 14 hours after it
        // ends in UTC: a day more is allowed.
        if today > day + 1 {
            return Err(Invalid::Expired(last.clone()));
        }
    }
    Ok(licence)
}

/// The public keys accepted: the publisher's, and in development builds
/// (for end-to-end tests) one given as hex in FRDS_LICENCE_TEST_KEY.
pub fn accepted_keys() -> Vec<[u8; 32]> {
    #[allow(unused_mut)]
    let mut keys = vec![PUBLIC_KEY];
    #[cfg(debug_assertions)]
    if let Some(k) = std::env::var("FRDS_LICENCE_TEST_KEY").ok().and_then(|h| parse_hex(&h)) {
        keys.push(k);
    }
    keys
}

#[cfg(debug_assertions)]
fn parse_hex(h: &str) -> Option<[u8; 32]> {
    let h = h.trim();
    if h.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&h[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

/// Today, in days since 1970-01-01 (UTC).
pub fn today() -> i64 {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    (secs / 86_400) as i64
}

/// Days since 1970-01-01 of a YYYY-MM-DD date.
fn day_number(date: &str) -> Option<i64> {
    let mut parts = date.split('-');
    let y: i64 = parts.next()?.parse().ok()?;
    let m: i64 = parts.next()?.parse().ok()?;
    let d: i64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    // Howard Hinnant's days_from_civil.
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::signature::{Ed25519KeyPair, KeyPair};

    fn pair(seed: u8) -> Ed25519KeyPair {
        Ed25519KeyPair::from_seed_unchecked(&[seed; 32]).unwrap()
    }

    fn public(p: &Ed25519KeyPair) -> [u8; 32] {
        p.public_key().as_ref().try_into().unwrap()
    }

    fn issue(p: &Ed25519KeyPair, payload: &str) -> String {
        let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        format!("{PREFIX}{}.{}", b64.encode(payload), b64.encode(p.sign(payload.as_bytes())))
    }

    const BODY: &str = r#"{"v":1,"id":"L1","name":"A Holder","issued":"2026-12-03","expires":"2027-12-31"}"#;

    #[test]
    fn dates_count_days() {
        assert_eq!(day_number("1970-01-01"), Some(0));
        assert_eq!(day_number("2000-03-01"), Some(11_017));
        assert_eq!(day_number("2026-12-03"), Some(20_790));
        assert_eq!(day_number("2026-13-01"), None);
        assert_eq!(day_number("soon"), None);
    }

    #[test]
    fn accepts_a_key_signed_by_the_publisher() {
        let p = pair(1);
        let l = verify(&issue(&p, BODY), &[public(&p)], day_number("2027-12-31").unwrap()).unwrap();
        assert_eq!((l.name.as_str(), l.expires.as_deref()), ("A Holder", Some("2027-12-31")));
        // With spaces or a line end around it, as pasted.
        assert!(verify(&format!("  {}\n", issue(&p, BODY)), &[public(&p)], 0).is_ok());
        let forever = r#"{"v":1,"id":"L2","name":"B","issued":"2026-12-03","expires":null}"#;
        assert!(verify(&issue(&p, forever), &[public(&p)], i64::MAX / 2).is_ok());
    }

    #[test]
    fn the_last_day_holds_to_its_end_anywhere() {
        let p = pair(1);
        let key = issue(&p, BODY);
        // 2027-12-31 is still the last day somewhere until 2028-01-01 ends in UTC.
        assert!(verify(&key, &[public(&p)], day_number("2027-12-31").unwrap()).is_ok());
        assert!(verify(&key, &[public(&p)], day_number("2028-01-01").unwrap()).is_ok());
        assert_eq!(verify(&key, &[public(&p)], day_number("2028-01-02").unwrap()), Err(Invalid::Expired("2027-12-31".into())));
    }

    #[test]
    fn refuses_other_signers_changes_expiry_and_junk() {
        let p = pair(1);
        let key = issue(&p, BODY);
        assert_eq!(verify(&key, &[public(&pair(2))], 0), Err(Invalid::Signature));
        // The payload changed after signing: a later expiry.
        let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        let sig = key.rsplit('.').next().unwrap();
        let forged = format!("{PREFIX}{}.{sig}", b64.encode(BODY.replace("2027", "2099")));
        assert_eq!(verify(&forged, &[public(&p)], 0), Err(Invalid::Signature));
        assert_eq!(verify(&key, &[public(&p)], day_number("2028-01-02").unwrap()), Err(Invalid::Expired("2027-12-31".into())));
        for junk in ["", "frds-pro-1.", "frds-pro-1.abc", "frds-pro-1.!!.??", "hello", &key.replace("frds-pro-1.", "frds-pro-2.")] {
            assert_eq!(verify(junk, &[public(&p)], 0), Err(Invalid::Malformed), "{junk}");
        }
        // Signed, but not a licence.
        assert_eq!(verify(&issue(&p, "[1,2]"), &[public(&p)], 0), Err(Invalid::Malformed));
    }
}
