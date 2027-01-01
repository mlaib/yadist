#!/usr/bin/env bash
# Builds a source package of the R package that holds its own copy of the
# Rust crate: r/exactdist_<version>.tar.gz. Install it with
# `R CMD INSTALL exactdist_<version>.tar.gz`.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

cp -R "$here/exactdist" "$work/exactdist"
rm -rf "$work/exactdist/src/rust/target" "$work/exactdist/src/rust/vendor"
rm -f "$work/exactdist/src/"*.o "$work/exactdist/src/"*.so

core="$work/exactdist/src/rust/core"
mkdir "$core"
cp -R "$root/crates/exactdist/src" "$core/src"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/Cargo.toml" | head -n 1)"
cat > "$core/Cargo.toml" <<TOML
[package]
name = "exactdist"
version = "$version"
edition = "2021"
rust-version = "1.89"
license = "MIT"
authors = ["Mohamed Laib"]

[dependencies]
$(sed -n '/^\[dependencies\]/,$p' "$root/crates/exactdist/Cargo.toml" | tail -n +2)
TOML
sed -i.bak 's|path = "../../../../crates/exactdist"|path = "core"|' "$work/exactdist/src/rust/Cargo.toml"
rm "$work/exactdist/src/rust/Cargo.toml.bak"
grep -q 'path = "core"' "$work/exactdist/src/rust/Cargo.toml"

(cd "$here" && R CMD build --no-build-vignettes "$work/exactdist")
ls "$here"/exactdist_*.tar.gz
