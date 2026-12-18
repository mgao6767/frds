//! PostgreSQL, and servers that speak its protocol: signed in with a user name and password,
//! encrypted with rustls, each session read only.

use crate::{one_statement, Cancel, CatalogRow, Column, Error, Result, Server, Source, Tls};
use postgres::config::SslMode;
use postgres::error::SqlState;
use postgres::fallible_iterator::FallibleIterator;
use postgres::{CancelToken, Client, NoTls};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::DigitallySignedStruct;
use std::io::{Read, Write};
use std::sync::Arc;
use std::time::Duration;
use tokio_postgres_rustls::MakeRustlsConnect;

/// How long to wait for a server to answer, including a sign-in the user approves elsewhere (on
/// their phone, say), as some servers ask.
const CONNECT_WAIT: Duration = Duration::from_secs(120);

pub struct Pg {
    client: Client,
    cancel: CancelToken,
    tls: Option<MakeRustlsConnect>,
}

/// ring, as frds's other connections (ureq) use, rather than a second set of cryptography.
#[allow(deprecated)]
fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// The encryption a server is reached with: certificates checked against the system's, or (chosen
/// for a server) any certificate taken.
fn rustls_config(tls: Tls) -> Result<rustls::ClientConfig> {
    let builder = rustls::ClientConfig::builder_with_provider(provider()).with_safe_default_protocol_versions().map_err(|e| Error::Tls(e.to_string()))?;
    Ok(match tls {
        Tls::Unverified => builder.dangerous().with_custom_certificate_verifier(Arc::new(AnyCertificate(provider()))).with_no_client_auth(),
        _ => {
            let mut roots = rustls::RootCertStore::empty();
            roots.add_parsable_certificates(rustls_native_certs::load_native_certs().certs);
            builder.with_root_certificates(roots).with_no_client_auth()
        }
    })
}

/// Takes the server's certificate as it is: for a server whose certificate is its own making,
/// chosen by the user for that server. The connection is still encrypted.
#[derive(Debug)]
struct AnyCertificate(Arc<CryptoProvider>);

impl ServerCertVerifier for AnyCertificate {
    fn verify_server_cert(&self, _: &CertificateDer<'_>, _: &[CertificateDer<'_>], _: &ServerName<'_>, _: &[u8], _: UnixTime) -> std::result::Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(&self, m: &[u8], c: &CertificateDer<'_>, d: &DigitallySignedStruct) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(m, c, d, &self.0.signature_verification_algorithms)
    }
    fn verify_tls13_signature(&self, m: &[u8], c: &CertificateDer<'_>, d: &DigitallySignedStruct) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(m, c, d, &self.0.signature_verification_algorithms)
    }
    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

/// A PostgreSQL error as one of frds's, with what lies beneath it (the server's message, or why
/// the network failed).
fn error(e: postgres::Error) -> Error {
    if let Some(db) = e.as_db_error() {
        let code = db.code();
        return if *code == SqlState::INVALID_PASSWORD || *code == SqlState::INVALID_AUTHORIZATION_SPECIFICATION {
            Error::SignIn(db.message().to_string())
        } else if *code == SqlState::QUERY_CANCELED {
            Error::Stopped
        } else {
            let mut m = db.message().to_string();
            if let Some(d) = db.detail() {
                m.push_str(". ");
                m.push_str(d);
            }
            if let Some(h) = db.hint() {
                m.push_str(". ");
                m.push_str(h);
            }
            Error::Server(m)
        };
    }
    let mut text = e.to_string();
    let mut src = std::error::Error::source(&e);
    while let Some(s) = src {
        text.push_str(": ");
        text.push_str(&s.to_string());
        src = s.source();
    }
    let lower = text.to_lowercase();
    if lower.contains("tls") || lower.contains("certificate") || lower.contains("ssl") {
        Error::Tls(text)
    } else if lower.contains("password") || lower.contains("authentication") {
        Error::SignIn(text)
    } else {
        Error::Unreachable(text)
    }
}

impl Pg {
    pub fn connect(server: &Server, password: &str) -> Result<Pg> {
        let mut config = postgres::Config::new();
        config
            .host(&server.host)
            .port(server.port)
            .dbname(&server.database)
            .user(&server.user)
            .password(password)
            .application_name("frds")
            .connect_timeout(CONNECT_WAIT);
        let (client, tls) = match server.tls {
            Tls::Off => {
                config.ssl_mode(SslMode::Disable);
                (config.connect(NoTls).map_err(error)?, None)
            }
            t => {
                config.ssl_mode(SslMode::Require);
                let tls = MakeRustlsConnect::new(rustls_config(t)?);
                (config.connect(tls.clone()).map_err(error)?, Some(tls))
            }
        };
        let mut pg = Pg { cancel: client.cancel_token(), client, tls };
        // Every transaction read only, and values written the same way whatever the server's
        // settings: times in UTC, dates as ISO, floating point numbers exactly.
        pg.client
            .batch_execute(
                "SET default_transaction_read_only = on; SET TimeZone = 'UTC'; SET DateStyle = 'ISO, YMD'; \
                 SET IntervalStyle = 'iso_8601'; SET extra_float_digits = 3; SET bytea_output = 'hex'",
            )
            .map_err(error)?;
        Ok(pg)
    }
}

const CATALOG: &str = "
SELECT n.nspname::text, c.relname::text, CASE WHEN c.relkind IN ('v', 'm') THEN 'view' ELSE 'table' END,
       c.reltuples::float8, obj_description(c.oid, 'pg_class'),
       has_schema_privilege(n.oid, 'USAGE') AND has_table_privilege(c.oid, 'SELECT'),
       a.attname::text, format_type(a.atttypid, a.atttypmod), col_description(c.oid, a.attnum)
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
WHERE c.relkind IN ('r', 'v', 'm', 'p', 'f') AND NOT c.relispartition
  AND n.nspname NOT IN ('pg_catalog', 'information_schema') AND n.nspname NOT LIKE 'pg\\_toast%' AND n.nspname NOT LIKE 'pg\\_temp%'
ORDER BY 1, 2, a.attnum";

impl Source for Pg {
    fn version(&mut self) -> Result<String> {
        let v: String = self.client.query_one("SELECT version()", &[]).map_err(error)?.get(0);
        Ok(v.split(" on ").next().unwrap_or(&v).split(',').next().unwrap_or(&v).to_string())
    }

    fn catalog(&mut self, each: &mut dyn FnMut(CatalogRow)) -> Result<()> {
        let mut rows = self.client.query_raw(CATALOG, Vec::<String>::new()).map_err(error)?;
        while let Some(r) = rows.next().map_err(error)? {
            each(CatalogRow {
                schema: r.get(0),
                table: r.get(1),
                kind: r.get(2),
                rows: r.get(3),
                table_comment: r.get(4),
                readable: r.get::<_, Option<bool>>(5).unwrap_or(false),
                column: Column { name: r.get(6), dtype: r.get(7), comment: r.get(8) },
            });
        }
        Ok(())
    }

    fn describe(&mut self, sql: &str) -> Result<Vec<Column>> {
        let st = self.client.prepare(one_statement(sql)).map_err(error)?;
        Ok(st.columns().iter().map(|c| Column { name: c.name().to_string(), dtype: c.type_().name().to_string(), comment: None }).collect())
    }

    fn copy_csv(&mut self, sql: &str, out: &mut dyn Write, stopped: &dyn Fn() -> bool) -> Result<()> {
        // The query inside COPY, on lines of its own so a comment at its end ends there: one
        // statement only, in a transaction that cannot write.
        let copy = format!("COPY (\n{}\n) TO STDOUT WITH (FORMAT csv)", one_statement(sql));
        let mut tx = self.client.build_transaction().read_only(true).start().map_err(error)?;
        {
            let mut r = tx.copy_out(&copy).map_err(error)?;
            let mut buf = vec![0u8; 1 << 16];
            loop {
                if stopped() {
                    return Err(Error::Stopped);
                }
                let n = match r.read(&mut buf) {
                    Ok(n) => n,
                    Err(_) if stopped() => return Err(Error::Stopped),
                    Err(e) => match e.into_inner().and_then(|i| i.downcast::<postgres::Error>().ok()) {
                        Some(pe) => return Err(error(*pe)),
                        None => return Err(Error::Server("the server stopped sending the rows".into())),
                    },
                };
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])?;
            }
        }
        tx.rollback().map_err(error)?;
        Ok(())
    }

    fn canceller(&self) -> Cancel {
        let token = self.cancel.clone();
        let tls = self.tls.clone();
        Arc::new(move || {
            let _ = match &tls {
                Some(t) => token.cancel_query(t.clone()),
                None => token.cancel_query(NoTls),
            };
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real server, named by FRDS_PG_TEST as `host port database user password tls`: run by
    /// hand (`cargo test -- --ignored`), never by default, and against a server made for it.
    fn server() -> Option<(Server, String)> {
        let v = std::env::var("FRDS_PG_TEST").ok()?;
        let p: Vec<&str> = v.split_whitespace().collect();
        let tls = match p.get(5).copied() {
            Some("off") => Tls::Off,
            Some("unverified") => Tls::Unverified,
            _ => Tls::Verify,
        };
        Some((
            Server { id: "t".into(), name: "test".into(), kind: crate::Kind::Postgres, host: p[0].into(), port: p[1].parse().ok()?, database: p[2].into(), user: p[3].into(), tls },
            p[4].into(),
        ))
    }

    #[test]
    #[ignore]
    fn a_real_server_is_read_and_never_written() {
        let Some((s, pw)) = server() else { return };
        let mut pg = Pg::connect(&s, &pw).unwrap();
        assert!(pg.version().unwrap().starts_with("PostgreSQL"));
        let mut n = 0;
        pg.catalog(&mut |_| n += 1).unwrap();
        assert!(n > 0);
        let cols = pg.describe("select 1::int as a, 'x'::text as b, now() as c, 1.5::numeric as d").unwrap();
        assert_eq!(cols.iter().map(|c| c.dtype.as_str()).collect::<Vec<_>>(), ["int4", "text", "timestamptz", "numeric"]);
        let mut out = Vec::new();
        pg.copy_csv("select 1 as a, '' as b, null::text as c, 'a,b' as d; ", &mut out, &|| false).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "1,\"\",,\"a,b\"\n");
        // Writing is refused, a second statement too.
        let e = pg.copy_csv("insert into frds_never(a) values (1) returning a", &mut Vec::new(), &|| false).unwrap_err();
        assert!(matches!(e, Error::Server(_)), "{e}");
        let e = pg.describe("select 1; select 2").unwrap_err();
        assert!(e.to_string().contains("multiple commands"), "{e}");
        // A long query is stopped from another thread.
        let cancel = pg.canceller();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            cancel();
        });
        let e = pg.copy_csv("select pg_sleep(30)", &mut Vec::new(), &|| false).unwrap_err();
        assert!(matches!(e, Error::Stopped), "{e}");
        // And the connection goes on working after.
        assert!(pg.version().is_ok());
    }

    #[test]
    #[ignore]
    fn a_wrong_password_is_said_so() {
        let Some((s, _)) = server() else { return };
        let e = Pg::connect(&s, "certainly-not-the-password").err().unwrap();
        assert!(matches!(e, Error::SignIn(_)), "{e}");
    }
}
