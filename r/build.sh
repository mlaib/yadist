#!/usr/bin/env bash
# Builds a source package of the R package that holds its own copy of the
# Rust crate: r/yadist_<version>.tar.gz. Install it with
# `R CMD INSTALL yadist_<version>.tar.gz`.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

cp -R "$here/yadist" "$work/yadist"
rm -rf "$work/yadist/src/rust/target" "$work/yadist/src/rust/vendor"
rm -f "$work/yadist/src/"*.o "$work/yadist/src/"*.so

core="$work/yadist/src/rust/core"
mkdir "$core"
cp -R "$root/crates/yadist/src" "$core/src"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/Cargo.toml" | head -n 1)"
cat > "$core/Cargo.toml" <<TOML
[package]
name = "yadist"
version = "$version"
edition = "2021"
rust-version = "1.89"
license = "MIT"
authors = ["Mohamed Laib"]

[dependencies]
$(sed -n '/^\[dependencies\]/,$p' "$root/crates/yadist/Cargo.toml" | tail -n +2)
TOML
sed -i.bak 's|path = "../../../../crates/yadist"|path = "core"|' "$work/yadist/src/rust/Cargo.toml"
rm "$work/yadist/src/rust/Cargo.toml.bak"
grep -q 'path = "core"' "$work/yadist/src/rust/Cargo.toml"

(cd "$here" && R CMD build --no-build-vignettes "$work/yadist")
ls "$here"/yadist_*.tar.gz
