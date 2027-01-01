#!/usr/bin/env bash
# Builds a source package of the R package that holds its own copy of the
# Rust crate: r/fastdist_<version>.tar.gz. Install it with
# `R CMD INSTALL fastdist_<version>.tar.gz`.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

cp -R "$here/fastdist" "$work/fastdist"
rm -rf "$work/fastdist/src/rust/target" "$work/fastdist/src/rust/vendor"
rm -f "$work/fastdist/src/"*.o "$work/fastdist/src/"*.so

core="$work/fastdist/src/rust/core"
mkdir "$core"
cp -R "$root/crates/fastdist/src" "$core/src"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/Cargo.toml" | head -n 1)"
cat > "$core/Cargo.toml" <<TOML
[package]
name = "fastdist"
version = "$version"
edition = "2021"
rust-version = "1.89"
license = "MIT"
authors = ["Mohamed Laib"]

[dependencies]
$(sed -n '/^\[dependencies\]/,$p' "$root/crates/fastdist/Cargo.toml" | tail -n +2)
TOML
sed -i.bak 's|path = "../../../../crates/fastdist"|path = "core"|' "$work/fastdist/src/rust/Cargo.toml"
rm "$work/fastdist/src/rust/Cargo.toml.bak"
grep -q 'path = "core"' "$work/fastdist/src/rust/Cargo.toml"

(cd "$here" && R CMD build --no-build-vignettes "$work/fastdist")
ls "$here"/fastdist_*.tar.gz
