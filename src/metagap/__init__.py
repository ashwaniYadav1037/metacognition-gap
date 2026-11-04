"""Compare language-model metacognition with human participants from the Confidence Database."""

from .compare import comparison_figure, human_percentiles, summary
from .confdb import FitCriteria, UnsupportedDataset, fit_dataset_file, fit_directory, fit_subjects, normalize
from .models import PROMPT_TEMPLATE, load_model_results, parse_reply, query_openai_compatible

__version__ = "0.1.0"
