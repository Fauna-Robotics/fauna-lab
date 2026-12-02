#!/bin/bash
# Isaac Sim's own license check: it exits non-zero unless the container was started with
# -e ACCEPT_EULA=Y.
/isaac-sim/license.sh >&2 || exit 1
exec "$@"
