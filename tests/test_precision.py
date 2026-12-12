from slmesh.precision import choose_bits, memory_gb

BOTH = [7.6, 8.0]  # Qwen2.5-7B and Foundation-Sec 8B


def test_big_machine_gets_8_bit_and_small_machines_get_4_bit():
    assert choose_bits(32, BOTH)[0] == 8
    assert choose_bits(26, BOTH)[0] == 8
    assert choose_bits(24, BOTH)[0] == 4  # 17 GB of models + 8 GB left for the system does not fit in 24
    assert choose_bits(16, BOTH)[0] == 4
    assert choose_bits(64, BOTH)[0] == 8


def test_one_model_fits_8_bit_on_an_18_gb_machine_not_a_16_gb_one():
    assert choose_bits(18, [7.6])[0] == 8
    assert choose_bits(16, [7.6])[0] == 4


def test_too_small_says_so():
    bits, why = choose_bits(8, BOTH)
    assert bits == 4 and "fewer or smaller" in why


def test_a_choice_is_obeyed_but_a_bad_one_is_flagged():
    assert choose_bits(32, BOTH, 4) == (4, "4-bit as asked")
    assert "has 16 GB" in choose_bits(16, BOTH, 8)[1] and choose_bits(16, BOTH, 8)[0] == 8


def test_unknown_memory_uses_the_default():
    assert choose_bits(None, BOTH)[0] == 8


def test_memory_is_read_here():
    assert (memory_gb() or 1) > 0
