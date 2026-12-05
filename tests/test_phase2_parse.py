import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "phase2"))
import baseline as B  # noqa: E402


def test_mcq_letter_reads_short_and_wordy_replies():
    assert B.mcq_letter("C \n") == "C"
    assert B.mcq_letter("A) Backup") == "A"
    assert B.mcq_letter("A\n\nThe best option is A.") == "A"
    assert B.mcq_letter("A proxy ticket is a kind of token. The correct answer is **D**.") == "D"
    assert B.mcq_letter("To answer this we look at each.\n\n**B**") == "B"
    assert B.mcq_letter("A proxy ticket is a kind of token and") is None


def test_intent_and_smishing():
    labels = ["card_not_working", "exchange_charge"]
    assert B.parse("intent", "exchange_charge \n", labels) == "exchange_charge"
    assert B.parse("intent", "no idea", labels) is None
    assert B.parse("smishing", "Scam", None) == "scam"
    assert B.parse("smishing", "scam or benign", None) is None
