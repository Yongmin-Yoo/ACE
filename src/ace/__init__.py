"""ACE: Adaptive Cost-Efficient Evaluation for Reliable Patent Claim Generation.

Official implementation of the EMNLP 2026 Findings paper:
"Adaptive Cost-Efficient Evaluation for Reliable Patent Claim Generation"
(Yongmin Yoo, Qiongkai Xu, Longbing Cao).
"""

__version__ = "1.0.0"

from ace.taxonomy import (
    BINARY_LABEL_TO_ID,
    ERROR_TYPES,
    ID_TO_BINARY_LABEL,
    ID_TO_LABEL,
    LABEL_TO_ID,
    MPEP_DEFINITIONS,
    NUM_CLASSES,
    NUM_ERROR_TYPES,
)

__all__ = [
    "__version__",
    "BINARY_LABEL_TO_ID",
    "ERROR_TYPES",
    "ID_TO_BINARY_LABEL",
    "ID_TO_LABEL",
    "LABEL_TO_ID",
    "MPEP_DEFINITIONS",
    "NUM_CLASSES",
    "NUM_ERROR_TYPES",
]
