"""Which precision to run the models at: 8-bit by default, 4-bit on a machine without room for it.

Sizes are what was measured for Qwen2.5-7B and Foundation-Sec 8B (research/quant/README.md): about 1.1 GB of memory per billion
parameters at 8-bit and about 0.65 GB at 4-bit, including the working memory of the answer. HEADROOM is what is left for the
system, other programs and long conversations.
"""
from __future__ import annotations

import os

GB_PER_BILLION = {8: 1.1, 4: 0.65}
HEADROOM_GB = {8: 8.0, 4: 6.0}


def memory_gb() -> float | None:
    """Total memory of this machine, or None when it cannot be read (e.g. Windows)."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def need_gb(billions: list[float], bits: int) -> float:
    return sum(billions) * GB_PER_BILLION[bits]


def choose_bits(ram_gb: float | None, billions: list[float], wanted: int | str = "auto") -> tuple[int, str]:
    """(bits, a sentence saying why). `wanted` 8 or 4 is obeyed (with a warning when it will not fit); "auto" picks 8 if it fits."""
    if wanted in (4, 8):
        bits = int(wanted)
        if ram_gb is not None and need_gb(billions, bits) + HEADROOM_GB[bits] > ram_gb:
            return bits, f"{bits}-bit as asked, but it needs about {need_gb(billions, bits):.0f} GB and this machine has {ram_gb:.0f} GB"
        return bits, f"{bits}-bit as asked"
    if ram_gb is None:
        return 8, "8-bit (this machine's memory could not be read, so the default is used)"
    for bits in (8, 4):
        if need_gb(billions, bits) + HEADROOM_GB[bits] <= ram_gb:
            reason = "fits in this machine's memory" if bits == 8 else "8-bit would not leave room for the system"
            return bits, f"{bits}-bit: the models need about {need_gb(billions, bits):.0f} GB of {ram_gb:.0f} GB, {reason}"
    return 4, (f"even 4-bit needs about {need_gb(billions, 4) + HEADROOM_GB[4]:.0f} GB with room for the system and this machine has "
               f"{ram_gb:.0f} GB: use fewer or smaller models")
