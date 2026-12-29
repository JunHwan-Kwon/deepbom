"""Exercise launcher trust configuration with an ephemeral local HTTPS server."""
import http.server, os, pathlib, ssl, subprocess, tempfile, threading
root = pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='deepbom-tls-') as tmp:
    d = pathlib.Path(tmp)
    def openssl(*args):
        subprocess.run(['openssl', *args], cwd=d, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for name in ('ca', 'wrong'):
        openssl('req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1', '-subj', '/CN=DEEPBOM test CA', '-keyout', name+'.key', '-out', name+'.pem')
    openssl('req', '-newkey', 'rsa:2048', '-nodes', '-subj', '/CN=localhost', '-keyout', 'server.key', '-out', 'server.csr')
    (d/'extensions').write_text('subjectAltName=DNS:localhost\nextendedKeyUsage=serverAuth\n')
    openssl('x509', '-req', '-in', 'server.csr', '-CA', 'ca.pem', '-CAkey', 'ca.key', '-CAcreateserial', '-days', '1', '-extfile', 'extensions', '-out', 'server.pem')
    (d/'empty.pem').write_text('')
    for name, label in [('invalid-der.pem', 'CERTIFICATE'), ('unsupported.pem', 'PUBLIC KEY')]:
        (d/name).write_text((d/'ca.pem').read_text() + f'\n-----BEGIN {label}-----\nAA==\n-----END {label}-----\n')
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'local trust fixture')
        def log_message(self, *_): pass
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(d/'server.pem'), str(d/'server.key'))
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    env = {**os.environ, 'DEEPBOM_TEST_TLS_URL': f'https://localhost:{server.server_port}/',
           'DEEPBOM_TEST_TLS_CA': str(d/'ca.pem'), 'DEEPBOM_TEST_TLS_BAD_CA': str(d/'wrong.pem'),
           'SSL_CERT_FILE': str(d/'ca.pem'), 'NO_PROXY': 'localhost,127.0.0.1'}
    try:
        subprocess.run(['cargo', 'test', '--locked', '--manifest-path', str(root/'channels/cargo/Cargo.toml'), 'network::tests', '--', '--nocapture'], env=env, check=True)
    finally:
        server.shutdown(); server.server_close(); thread.join()
print('TLS contract: explicit CA accepted; untrusted CA, wrong hostname and invalid overrides rejected.')
