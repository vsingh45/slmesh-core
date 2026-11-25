"""Optional trainers for `slmesh tune`. Importing this package registers them; each one imports its heavy
dependencies (mlx-lm, peft, scikit-learn) only when it trains, so the core never needs them."""
from .agl_rl import AglRlTrainer  # noqa: F401
from .mlx_lora import MlxLoraTrainer  # noqa: F401
from .peft_lora import PeftLoraTrainer  # noqa: F401
from .tfidf_full import TfidfFullTrainer  # noqa: F401
