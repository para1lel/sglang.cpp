#!/usr/bin/env bash
set -euo pipefail

root=${SGLANG_HOST_ROOT:-/data1/shared/dongwu.chen}
proxy=http://127.0.0.1:7890
epp=llm-d-epp-1.1.0-loopback
epp_sha256=e2fdedf1bcc32f9b7dce3a9533c6437711e625edc0f476e87bd5c6e34f1871b6
envoy=envoy-1.40.2
envoy_sha256=1d64506e25c1844f146162ddb2ece7010fa4e784faddb40a079021491f1f03cc

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

verify_binary() {
    [[ -f $1 && -x $1 ]] || fail "Missing executable $1"
    printf '%s  %s\n' "$2" "$1" | sha256sum --check
}

fetch() {
    curl -q --fail --location --silent --show-error --proto '=https' \
        --noproxy '' --proxy "$proxy" --connect-timeout 20 --max-time 600 "$1" -o "$2"
}

fetch_envoy() {
    local release=https://github.com/envoyproxy/envoy/releases/download/v1.40.2
    local source=https://raw.githubusercontent.com/envoyproxy/envoy
    local commit=b2d89e0ae53916f28770771fbdd49c5c99c5c5a2
    fetch "$release/$envoy-linux-x86_64" "runtime/bin/$envoy"
    fetch "$source/$commit/LICENSE" runtime/share/licenses/ENVOY-LICENSE
    fetch "$source/$commit/NOTICE" runtime/share/licenses/ENVOY-NOTICE
    (cd runtime/share/licenses && sha256sum --check <<'SUMS'
cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30  ENVOY-LICENSE
329d90738f1ee3633da8e7439ea6f9624ec6274a9cbd72437aafa0e8df9de32e  ENVOY-NOTICE
SUMS
    )
}

verify_modules() {
    sha256sum --check <<'SUMS'
fcd21cc61ddc9d9ddc0ab1a718d4712440a13fc22ddb8477aec4016aea495be9  go.mod
56ccf6d4511b6e9b0acce07e69be0720f763c14ca5cc96595a158708d3a3e791  go.sum
SUMS
}

loopback_overlay() {
    sha256sum --check <<'SUMS'
9279ccbf52fee458e3acc2836064895f53c8802eec5542593f62be9946e358ab  internal/runnable/grpc.go
a913a9740f16c1dbde6a3480ad59fe04b268acc9fe751415a55fddd3cde4a8dc  cmd/epp/runner/runner.go
SUMS
    sed 's/fmt.Sprintf(":%d", port)/fmt.Sprintf("127.0.0.1:%d", port)/' \
        internal/runnable/grpc.go > ../grpc.go
    sed 's/Addr: fmt.Sprintf(":%d", port)/Addr: fmt.Sprintf("127.0.0.1:%d", port)/' \
        cmd/epp/runner/runner.go > ../runner.go
    sha256sum --check <<'SUMS'
7bbe87deae50edc2a696fada8a71cc5315a167eb3d1372c470ce2de78f214c39  ../grpc.go
9b0fd980c6a4b648b6de026c65d44512b6b05bc46584d9779705653852092173  ../runner.go
SUMS
    cat > ../overlay.json <<'JSON'
{"Replace":{"internal/runnable/grpc.go":"../grpc.go","cmd/epp/runner/runner.go":"../runner.go"}}
JSON
}

build_epp() (
    commit=16d145f3078621f2ed4a7b795259be4692c58505
    fetch "https://codeload.github.com/llm-d/llm-d-router/tar.gz/$commit" router.tar.gz
    fetch https://go.dev/dl/go1.27.4.linux-amd64.tar.gz go.tar.gz
    sha256sum --check <<'SUMS'
4a72efcd2d0b3edbc9d9647a0bb8fe4aa478e0454250384c7d4bd26f2c26e16f  router.tar.gz
7226736c2339719cda28fbf3a54d71aa63bcefe376e98cef00034268dab24840  go.tar.gz
SUMS
    tar -xzf router.tar.gz
    tar -xzf go.tar.gz
    mkdir tmp
    go=(env -i HOME="$PWD" PATH="$PWD/go/bin:/usr/bin:/bin" GOENV=off GOWORK=off
        GOTOOLCHAIN=local GOTELEMETRY=off GOPATH="$PWD/gopath" GOMODCACHE="$PWD/modules"
        TMPDIR="$PWD/tmp" CGO_ENABLED=0 GOMAXPROCS=16 GOOS=linux GOARCH=amd64 GOAMD64=v1)
    cd "llm-d-router-$commit"
    verify_modules
    chmod a-w go.mod go.sum
    loopback_overlay
    "${go[@]}" GOPROXY=https://proxy.golang.org HTTPS_PROXY="$proxy" go mod download
    verify_modules
    "${go[@]}" GOPROXY=off go mod verify
    version=github.com/llm-d/llm-d-router/version
    ldflags="-s -w -X $version.CommitSHA=$commit -X $version.BuildRef=v1.1.0-loopback"
    "${go[@]}" GOPROXY=off go build -mod=readonly -trimpath -buildvcs=false \
        -overlay ../overlay.json -ldflags "$ldflags" -o "../runtime/bin/$epp" cmd/epp/main.go
    verify_modules
    cp LICENSE ../runtime/share/licenses/EPP-LICENSE
    cd ..
    find modules go/src/vendor go/src/crypto/internal/boring go/LICENSE go/PATENTS \
        -type f \( -iname 'license*' -o -iname 'notice*' -o -iname 'copying*' -o -iname patents \) \
        -exec cp --parents -t runtime/share/licenses -- {} +
)

install_binary() (
    tool=$1
    digest=$2
    runtime=$root/software/$tool
    link=$root/bin/$tool
    if [[ -e $link || -L $link ]]; then
        verify_binary "$link" "$digest"
        exit 0
    fi
    if [[ -e $runtime || -L $runtime ]]; then
        verify_binary "$runtime/bin/$tool" "$digest"
    else
        stage=$(mktemp -d -- "$root/software/.llmd.XXXXXXXX")
        trap 'chmod -R u+w "$stage" && rm -rf -- "$stage"' EXIT
        cd -- "$stage"
        mkdir -p runtime/bin runtime/share/licenses
        "$3"
        chmod 755 "runtime/bin/$tool"
        verify_binary "runtime/bin/$tool" "$digest"
        mv -Tn -- runtime "$runtime"
        [[ ! -d runtime ]] || fail "Installation path already exists: $runtime"
    fi
    ln -sT -- "$runtime/bin/$tool" "$link"
)

[[ $(uname -sm) == 'Linux x86_64' ]] || fail 'llm-d requires Linux x86_64 on this host.'
[[ -x /usr/bin/openssl && -f /usr/bin/openssl ]] || fail 'Missing executable /usr/bin/openssl'
[[ $root == /* ]] || fail 'SGLANG_HOST_ROOT must be absolute.'
if [[ $# == 1 && $1 == --check ]]; then
    verify_binary "$root/bin/$epp" "$epp_sha256"
    verify_binary "$root/bin/$envoy" "$envoy_sha256"
    exit 0
fi
[[ $# == 0 ]] || fail "Usage: bash $0 [--check]"
mkdir -p -- "$root/software" "$root/bin"
install_binary "$envoy" "$envoy_sha256" fetch_envoy
install_binary "$epp" "$epp_sha256" build_epp
