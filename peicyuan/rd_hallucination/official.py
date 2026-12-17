"""Import only the official CPU parser/scorer; never wrappers or runners."""
import sys
from .common import OFFICIAL

# Upstream is read-only, including bytecode caches.
sys.dont_write_bytecode = True
if str(OFFICIAL) not in sys.path:
    sys.path.insert(0, str(OFFICIAL))

from inference.runner.vote_parser_robustness import (  # noqa: E402
    ARTIFACTS, MAPPING_PROMPT, _normalize_artifact, parse_artifact_map,
)
from inference.eval_accuracy import get_prediction  # noqa: E402
