"""Compare language-model metacognition with human participants from the Confidence Database."""

from .compare import comparison_figure, human_percentiles, summary
from .confdb import FitCriteria, UnsupportedDataset, fit_dataset_file, fit_directory, fit_subjects, normalize
from .datasets import boolq_to_items
from .models import (
    LOGPROB_TEMPLATE,
    PROMPT_TEMPLATE,
    load_model_results,
    parse_logprob_response,
    parse_reply,
    query_logprobs_openai_compatible,
    query_openai_compatible,
)

__version__ = "0.2.0"
