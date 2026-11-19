"""Optional trainers for `slmesh tune`. Importing this package registers the ones whose
dependencies are installed; the core never needs them."""
from .mlx_lora import MlxLoraTrainer  # noqa: F401
