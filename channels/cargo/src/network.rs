use std::{env, fs::File, io::Read, path::Path, time::Duration};
use ureq::tls::{parse_pem, PemItem, RootCerts, TlsConfig};

// Explicit CA bundles replace trust roots. An invalid override must not silently
// fall back to another trust store. Otherwise use the host's certificate policy.
fn roots(path: Option<&Path>) -> Result<RootCerts, String> {
    let Some(path) = path else {
        return Ok(RootCerts::PlatformVerifier);
    };
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|f| f.take(4 * 1024 * 1024 + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("Cannot read SSL_CERT_FILE {}: {e}", path.display()))?;
    if bytes.len() > 4 * 1024 * 1024 {
        return Err("SSL_CERT_FILE exceeds 4 MiB".into());
    }
    let pem = std::str::from_utf8(&bytes).map_err(|_| "SSL_CERT_FILE must be PEM text")?;
    for line in pem.lines().map(str::trim) {
        if (line.starts_with("-----BEGIN ") && line != "-----BEGIN CERTIFICATE-----")
            || (line.starts_with("-----END ") && line != "-----END CERTIFICATE-----")
        {
            return Err("SSL_CERT_FILE must contain only CA certificates".into());
        }
    }
    let mut validated = rustls::RootCertStore::empty();
    let mut certificates = Vec::new();
    for item in parse_pem(&bytes) {
        match item.map_err(|e| format!("Invalid SSL_CERT_FILE PEM: {e}"))? {
            PemItem::Certificate(cert) => {
                validated
                    .add(rustls::pki_types::CertificateDer::from(cert.der().to_vec()))
                    .map_err(|e| format!("Invalid SSL_CERT_FILE certificate: {e}"))?;
                certificates.push(cert);
            }
            _ => return Err("SSL_CERT_FILE must contain only CA certificates".into()),
        }
    }
    if certificates.is_empty()
        || pem.matches("-----BEGIN CERTIFICATE-----").count() != certificates.len()
        || pem.matches("-----END CERTIFICATE-----").count() != certificates.len()
    {
        return Err("SSL_CERT_FILE contains no CA certificates".into());
    }
    Ok(RootCerts::Specific(certificates.into()))
}

pub(crate) fn agent() -> Result<ureq::Agent, String> {
    let ca = env::var_os("SSL_CERT_FILE");
    agent_with_ca(ca.as_deref().map(Path::new))
}

fn agent_with_ca(ca: Option<&Path>) -> Result<ureq::Agent, String> {
    Ok(ureq::Agent::config_builder()
        .tls_config(TlsConfig::builder().root_certs(roots(ca)?).build())
        .timeout_global(Some(Duration::from_secs(180)))
        .build()
        .into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn platform_trust_and_missing_override() {
        assert!(matches!(roots(None).unwrap(), RootCerts::PlatformVerifier));
        assert!(roots(Some(Path::new("/nonexistent/deepbom-ca.pem"))).is_err());
        assert!(roots(Some(Path::new("Cargo.toml"))).is_err());
    }
    // The integration runner supplies a local HTTPS server and fresh CA fixtures.
    // Ordinary cargo test needs no network or host trust-store modification.
    #[test]
    fn local_tls_contract() {
        let Ok(url) = env::var("DEEPBOM_TEST_TLS_URL") else {
            return;
        };
        let ca = env::var_os("DEEPBOM_TEST_TLS_CA").expect("test CA");
        let bad = env::var_os("DEEPBOM_TEST_TLS_BAD_CA").expect("wrong test CA");
        for name in ["empty.pem", "invalid-der.pem", "unsupported.pem"] {
            assert!(
                roots(Some(Path::new(&ca).parent().unwrap().join(name).as_path())).is_err(),
                "{name}"
            );
        }
        // SSL_CERT_FILE reaches the actual launcher entry point.
        assert!(agent().unwrap().get(&url).call().is_ok());
        assert!(agent_with_ca(Some(Path::new(&ca)))
            .unwrap()
            .get(&url)
            .call()
            .is_ok());
        assert!(agent_with_ca(Some(Path::new(&bad)))
            .unwrap()
            .get(&url)
            .call()
            .is_err());
        let wrong_host = url.replace("localhost", "127.0.0.1");
        assert!(agent_with_ca(Some(Path::new(&ca)))
            .unwrap()
            .get(&wrong_host)
            .call()
            .is_err());
    }
}
