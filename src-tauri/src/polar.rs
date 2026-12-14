//! frds Pro subscriptions, sold through Polar (polar.sh).
//!
//! A subscription comes with a licence key that Polar issues and can revoke
//! (when the subscription ends). frds activates the key once on each computer,
//! which counts the computer against the key's limit, keeps the activation next
//! to the key, and asks Polar now and then whether it still holds. Between
//! checks, and for a while when Polar cannot be reached, the key is taken as it
//! was last found. These endpoints are Polar's public ones for desktop apps:
//! they need no secret, so none ships in frds.
//!
//! What is sent: the key, frds's organisation at Polar, and a label for the
//! computer (its name). Nothing about the person's projects.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;

/// frds at Polar. Public: it names the seller, it is no secret.
pub const ORGANIZATION: &str = "21081b5b-7f77-4e78-82ed-8507bfe9f694";
/// Where frds Pro is bought.
pub const CHECKOUT: &str = "https://buy.polar.sh/polar_cl_VMm84jDdEUnaH8srlOXPrddflm4UwbtKfXCwe4RsWTG";
/// Where a buyer manages the subscription and the computers a key is on.
pub const PORTAL: &str = "https://polar.sh/frds-io/portal";

/// How often a key is checked again.
pub const EVERY: u64 = 7 * 86_400;
/// How long a key holds without a check, as when the computer is offline.
pub const GRACE: u64 = 30 * 86_400;

/// A key activated on this computer, as last found.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Activation {
    /// Polar's id of the key.
    pub key_id: String,
    /// Polar's id of this computer's activation of it.
    pub activation_id: String,
    /// Who bought it, as Polar names them.
    pub name: String,
    /// When the key was issued, as YYYY-MM-DD.
    pub issued: String,
    /// When Polar last said the key holds, in seconds since 1970.
    pub checked: u64,
    /// Polar said the key no longer holds on this computer.
    #[serde(default)]
    pub revoked: bool,
}

#[derive(Debug, PartialEq)]
pub enum Problem {
    /// Polar does not know the key.
    Unknown,
    /// The key is on as many computers as it allows.
    NotPermitted,
    /// The key is no longer in force: its subscription has ended.
    Ended,
    /// Polar could not be reached.
    Offline,
    /// Polar answered something else.
    Other(String),
}

/// Whether `text` looks like a key Polar issued for frds Pro (they start FRDS-), so nothing
/// else is ever sent to Polar.
pub fn is_key(text: &str) -> bool {
    let t = text.trim();
    t.len() > 10 && t.len() < 200 && t.get(..5).is_some_and(|p| p.eq_ignore_ascii_case("FRDS-")) && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
}

/// frds's organisation at Polar. Development builds can name another (Polar's sandbox), for tests.
pub fn organization() -> String {
    #[cfg(debug_assertions)]
    if let Ok(o) = std::env::var("FRDS_POLAR_ORG") {
        return o;
    }
    ORGANIZATION.to_string()
}

/// Polar's address. Development builds can be pointed at another, for tests.
pub fn base() -> String {
    #[cfg(debug_assertions)]
    if let Ok(b) = std::env::var("FRDS_POLAR_API") {
        return b.trim_end_matches('/').to_string();
    }
    "https://api.polar.sh".to_string()
}

/// What this computer is called at Polar, in the list of the key's computers.
pub fn label() -> String {
    let name = std::env::var("COMPUTERNAME").or_else(|_| std::env::var("HOSTNAME")).unwrap_or_default();
    let name = name.trim();
    if name.is_empty() { "frds".to_string() } else { format!("frds on {name}") }
}

fn post(base: &str, path: &str, body: Value) -> std::result::Result<(u16, Value), Problem> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(15))).http_status_as_error(false).build().into();
    let mut r = agent
        .post(&format!("{base}/v1/customer-portal/license-keys/{path}"))
        .header("User-Agent", concat!("frds/", env!("CARGO_PKG_VERSION")))
        // The version of Polar's API these calls are written for, so a later one changes nothing here.
        .header("Polar-Version", "2026-10")
        .send_json(body)
        .map_err(|_| Problem::Offline)?;
    let status = r.status().as_u16();
    let text = r.body_mut().with_config().limit(256 * 1024).read_to_string().unwrap_or_default();
    Ok((status, serde_json::from_str(&text).unwrap_or(Value::Null)))
}

fn problem(status: u16, body: &Value) -> Problem {
    match status {
        404 => Problem::Unknown,
        // Polar's own refusal; a 403 from anything in between (a firewall) is not about the key.
        403 if body.get("error").and_then(Value::as_str) == Some("NotPermitted") => Problem::NotPermitted,
        _ => Problem::Other(body.get("detail").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| format!("HTTP {status}"))),
    }
}

/// Activate `key` on this computer, at `now` (seconds since 1970).
pub fn activate(base: &str, key: &str, label: &str, now: u64) -> std::result::Result<Activation, Problem> {
    let (status, body) = post(base, "activate", json!({"key": key.trim(), "organization_id": organization(), "label": label}))?;
    if status != 200 {
        let p = problem(status, &body);
        // Polar refuses alike a key on too many computers and one whose subscription has ended;
        // asked about the key alone, it knows an ended one no more (404), and still knows the other.
        if p == Problem::NotPermitted && matches!(post(base, "validate", json!({"key": key.trim(), "organization_id": organization()})), Ok((404, _))) {
            return Err(Problem::Ended);
        }
        return Err(p);
    }
    let k = &body["license_key"];
    let customer = &k["customer"];
    let name = [&customer["name"], &customer["billing_name"], &customer["email"]].into_iter().find_map(|v| v.as_str().filter(|s| !s.trim().is_empty())).unwrap_or("").to_string();
    let text = |v: &Value| v.as_str().unwrap_or("").to_string();
    Ok(Activation {
        key_id: text(&k["id"]),
        activation_id: text(&body["id"]),
        name,
        issued: text(&k["created_at"]).chars().take(10).collect(),
        checked: now,
        revoked: false,
    })
}

/// Ask Polar whether `key` still holds on this computer, and note the answer at `now`.
/// Offline leaves the activation as it was.
pub fn validate(base: &str, key: &str, a: &mut Activation, now: u64) -> std::result::Result<(), Problem> {
    let (status, body) = post(base, "validate", json!({"key": key.trim(), "organization_id": organization(), "activation_id": a.activation_id}))?;
    match status {
        200 => {
            a.checked = now;
            a.revoked = false;
            Ok(())
        }
        // Revoked, disabled, or this computer's activation removed (in Polar's portal).
        404 => {
            a.checked = now;
            a.revoked = true;
            Ok(())
        }
        _ => Err(problem(status, &body)),
    }
}

/// Free this computer's place on the key. Polar unreachable or the activation gone: nothing to do.
pub fn deactivate(base: &str, key: &str, activation_id: &str) {
    let _ = post(base, "deactivate", json!({"key": key.trim(), "organization_id": organization(), "activation_id": activation_id}));
}

/// Whether the key is to be checked again at `now`: a week on; at once when it was found
/// not to hold (a renewed subscription comes back on the next start), or when its last check
/// is dated after now.
pub fn due(a: &Activation, now: u64) -> bool {
    a.revoked || a.checked > now || now - a.checked >= EVERY
}

/// Why the activation grants nothing at `now`: revoked, or unchecked for longer than the grace (in days).
pub fn standing(a: &Activation, now: u64) -> std::result::Result<(), Standing> {
    if a.revoked {
        return Err(Standing::Revoked);
    }
    // A check dated more than a day ahead was not made by this clock: as good as none.
    if a.checked > now + 86_400 {
        return Err(Standing::Unchecked(0));
    }
    if now.saturating_sub(a.checked) > GRACE {
        return Err(Standing::Unchecked(now.saturating_sub(a.checked) / 86_400));
    }
    Ok(())
}

#[derive(Debug, PartialEq)]
pub enum Standing {
    Revoked,
    Unchecked(u64),
}

pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::sync::{Arc, Mutex};

    /// A stand-in for Polar on this computer: answers each path with a status and body,
    /// and records what was sent.
    type Seen = Arc<Mutex<Vec<(String, Value)>>>;

    fn fake(answers: Vec<(&'static str, u16, &'static str)>) -> (String, Seen) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { break };
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut len = 0;
                loop {
                    let mut h = String::new();
                    r.read_line(&mut h).unwrap();
                    if h.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; len];
                r.read_exact(&mut body).unwrap();
                log.lock().unwrap().push((path.clone(), serde_json::from_slice(&body).unwrap_or(Value::Null)));
                let (status, text) = answers.iter().find(|(p, ..)| path.ends_with(p)).map(|(_, s, t)| (*s, *t)).unwrap_or((500, "{}"));
                let _ = write!(s, "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len());
            }
        });
        (base, seen)
    }

    const ACTIVATED: &str = r#"{"id":"act-1","license_key_id":"key-1","label":"frds on PC","meta":{},"created_at":"2026-12-14T01:00:00Z",
        "license_key":{"id":"key-1","created_at":"2026-12-10T09:00:00Z","status":"granted","limit_activations":3,"customer":{"name":null,"email":"a@example.com"}}}"#;

    #[test]
    fn activating_keeps_who_and_which_computer() {
        let (base, seen) = fake(vec![("/activate", 200, ACTIVATED)]);
        let a = activate(&base, " FRDS-KEY \n", "frds on PC", 1_000).unwrap();
        assert_eq!(a, Activation { key_id: "key-1".into(), activation_id: "act-1".into(), name: "a@example.com".into(), issued: "2026-12-10".into(), checked: 1_000, revoked: false });
        let sent = seen.lock().unwrap();
        assert_eq!(sent[0].0, "/v1/customer-portal/license-keys/activate");
        assert_eq!(sent[0].1, json!({"key": "FRDS-KEY", "organization_id": ORGANIZATION, "label": "frds on PC"}));
    }

    #[test]
    fn activating_says_why_not() {
        // On as many computers as it allows: Polar still knows the key when asked about it alone.
        let (base, seen) = fake(vec![("/activate", 403, r#"{"error":"NotPermitted","detail":"License key activation limit already reached"}"#), ("/validate", 200, r#"{"id":"key-1","status":"granted"}"#)]);
        assert_eq!(activate(&base, "K", "L", 0), Err(Problem::NotPermitted));
        assert_eq!(seen.lock().unwrap()[1].1, json!({"key": "K", "organization_id": ORGANIZATION}), "the key alone, and no computer");
        // Its subscription ended: Polar refuses it the same way, and no longer knows it alone.
        let (base, _) = fake(vec![("/activate", 403, r#"{"error":"NotPermitted","detail":"License key is no longer active."}"#), ("/validate", 404, r#"{"error":"ResourceNotFound","detail":"License key is no longer active."}"#)]);
        assert_eq!(activate(&base, "K", "L", 0), Err(Problem::Ended));
        // Polar unsure on the second question: as it said first.
        let (base, _) = fake(vec![("/activate", 403, r#"{"error":"NotPermitted","detail":"x"}"#), ("/validate", 500, "{}")]);
        assert_eq!(activate(&base, "K", "L", 0), Err(Problem::NotPermitted));
        // A 403 that is not Polar's (a firewall's page) is not about the key.
        let (base, _) = fake(vec![("/activate", 403, "error code: 1010")]);
        assert!(matches!(activate(&base, "K", "L", 0), Err(Problem::Other(_))));
        let (base, _) = fake(vec![("/activate", 404, r#"{"error":"ResourceNotFound","detail":"x"}"#)]);
        assert_eq!(activate(&base, "K", "L", 0), Err(Problem::Unknown));
        let (base, _) = fake(vec![("/activate", 500, r#"{"detail":"down"}"#)]);
        assert_eq!(activate(&base, "K", "L", 0), Err(Problem::Other("down".into())));
        // Nothing listening.
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        assert_eq!(activate(&format!("http://{closed}"), "K", "L", 0), Err(Problem::Offline));
    }

    #[test]
    fn checking_notes_whether_the_key_still_holds() {
        let mut a = Activation { activation_id: "act-1".into(), checked: 0, ..Default::default() };
        let (base, seen) = fake(vec![("/validate", 200, r#"{"id":"key-1","status":"granted"}"#)]);
        validate(&base, "K", &mut a, 50).unwrap();
        assert_eq!((a.checked, a.revoked), (50, false));
        assert_eq!(seen.lock().unwrap()[0].1["activation_id"], "act-1");
        let (base, _) = fake(vec![("/validate", 404, r#"{"error":"ResourceNotFound","detail":"revoked"}"#)]);
        validate(&base, "K", &mut a, 60).unwrap();
        assert_eq!((a.checked, a.revoked), (60, true));
        // Offline: as it was.
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        assert_eq!(validate(&format!("http://{closed}"), "K", &mut a, 70), Err(Problem::Offline));
        assert_eq!((a.checked, a.revoked), (60, true));
    }

    #[test]
    fn removing_frees_the_computer() {
        let (base, seen) = fake(vec![("/deactivate", 204, "")]);
        deactivate(&base, "K", "act-1");
        let sent = seen.lock().unwrap();
        assert_eq!(sent[0].1, json!({"key": "K", "organization_id": ORGANIZATION, "activation_id": "act-1"}));
    }

    #[test]
    fn only_frds_keys_go_to_polar() {
        assert!(is_key(" FRDS-3F2A9C1E-0B7D-4E21-9A55-1C2D3E4F5A6B \n"));
        assert!(!is_key("hello") && !is_key("FRDS-") && !is_key("frds-pro-1.abc.def") && !is_key("FRDS-abc def ghi jkl"));
    }

    #[test]
    fn a_key_holds_for_the_grace_without_a_check() {
        let a = Activation { checked: 1_000, ..Default::default() };
        assert!(!due(&a, 1_000 + EVERY - 1) && due(&a, 1_000 + EVERY));
        assert!(due(&Activation { revoked: true, checked: 1_000, ..Default::default() }, 1_001), "an ended key is asked about again at once");
        assert!(due(&a, 999), "a check dated ahead is due");
        assert_eq!(standing(&Activation { checked: 1_000 + 2 * 86_400, ..Default::default() }, 1_000), Err(Standing::Unchecked(0)));
        assert_eq!(standing(&a, 1_000 + GRACE), Ok(()));
        assert_eq!(standing(&a, 1_000 + GRACE + 86_400), Err(Standing::Unchecked(31)));
        assert_eq!(standing(&Activation { revoked: true, checked: 1_000, ..Default::default() }, 1_000), Err(Standing::Revoked));
    }
}

/// A key bought through Polar's sandbox checkout, run against the sandbox itself. Opt-in
/// (needs the network and a sandbox purchase), with no window: run with `--ignored` and
/// FRDS_POLAR_API, FRDS_POLAR_ORG, FRDS_POLAR_TEST_KEY (a file holding the key) and
/// FRDS_POLAR_TEST_STATE (where the activation is kept between steps). First `bought_key_activates_and_holds`;
/// then end the subscription at Polar; then `ended_subscription_no_longer_holds`.
#[cfg(test)]
mod sandbox {
    use super::*;

    fn setup() -> (String, String, String) {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"));
        let key = std::fs::read_to_string(var("FRDS_POLAR_TEST_KEY")).unwrap().trim().to_string();
        (base(), key, var("FRDS_POLAR_TEST_STATE"))
    }

    #[test]
    #[ignore]
    fn bought_key_activates_and_holds() {
        let (base, key, state) = setup();
        assert!(base.contains("sandbox"), "only against the sandbox");
        assert!(is_key(&key));
        let mut a = activate(&base, &key, "frds sandbox test", now()).expect("the bought key activates");
        assert!(!a.activation_id.is_empty() && !a.key_id.is_empty());
        assert!(standing(&a, now()).is_ok());
        validate(&base, &key, &mut a, now()).expect("Polar answers the check");
        assert!(!a.revoked, "while the subscription runs, the key holds");
        assert!(standing(&a, now()).is_ok());
        std::fs::write(state, serde_json::to_string(&a).unwrap()).unwrap();
    }

    #[test]
    #[ignore]
    fn ended_subscription_no_longer_holds() {
        let (base, key, state) = setup();
        assert!(base.contains("sandbox"), "only against the sandbox");
        let mut a: Activation = serde_json::from_str(&std::fs::read_to_string(state).unwrap()).unwrap();
        validate(&base, &key, &mut a, now()).expect("Polar answers the check");
        assert!(a.revoked, "once the subscription has ended, the key no longer holds");
        assert_eq!(standing(&a, now()), Err(Standing::Revoked));
        assert!(due(&a, now()), "and it is asked about again at the next start");
        assert_eq!(activate(&base, &key, "frds sandbox test", now()), Err(Problem::Ended), "entered again, it is said to have ended, not to be on too many computers");
        deactivate(&base, &key, &a.activation_id);
    }
}
