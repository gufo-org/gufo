#!/usr/bin/env bash
# Regenerates the TLS fixtures of the tests/tooling/eval/http_client_parity.py and
# tests/ext/extension_manager/http_client_golden.py tests with
# the openssl CLI (3.4 or later). CI does not run it. The CA key is discarded.
#   ca.pem           test CA
#   server.pem       leaf for localhost and 127.0.0.1, issued by ca.pem
#   wrong-name.pem   leaf for wrong.invalid only, issued by ca.pem
#   self-signed.pem  self-signed leaf for localhost and 127.0.0.1
# All leaves use server.key. Each certificate is valid until the end of 2125.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
end=21251231235959Z
key() { openssl genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 -out "$1"; }
key "$work/ca.key"
key server.key
openssl req -x509 -new -key "$work/ca.key" -subj "/CN=Gufo test CA" -not_after $end \
  -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign" -out ca.pem
leaf() {
  local out=$1 cn=$2 san=$3
  shift 3
  openssl req -x509 -new -key server.key -subj "/CN=$cn" -not_after $end "$@" \
    -addext "basicConstraints=critical,CA:FALSE" -addext "extendedKeyUsage=serverAuth" \
    -addext "subjectAltName=$san" -out "$out"
}
san="DNS:localhost,IP:127.0.0.1"
leaf server.pem localhost "$san" -CA ca.pem -CAkey "$work/ca.key"
leaf wrong-name.pem wrong.invalid "DNS:wrong.invalid" -CA ca.pem -CAkey "$work/ca.key"
leaf self-signed.pem localhost "$san"
