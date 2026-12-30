"""Deprecated entry point for the native local model CLI."""

import logging
import sys
import warnings

from roomkit_providers.local_models.__main__ import main as main

if __name__ == "__main__":
    warnings.warn(
        "python -m roomkit.local_models is deprecated and will be removed in a future release. "
        "Use python -m roomkit_providers.local_models instead.",
        FutureWarning,
        stacklevel=1,
    )
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.exit(main())
