#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$root"

if [[ ! -f ../lagomath/build.zig.zon ]]; then
    echo "Missing local dependency: ../lagomath/build.zig.zon" >&2
    exit 1
fi

exec zig build --fork=../lagomath "$@"
