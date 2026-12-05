import pytest

from voiceguard.normalize import money_amounts, normalize, percentages


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Your outstanding is Rs 45,000", [45000]),
        ("you owe ₹1,25,000 today", [125000]),
        ("please pay 25k by friday", [25000]),
        ("the amount is one lakh twenty thousand", [120000]),
        ("EMI is twenty five thousand rupees", [25000]),
        ("1.5 lakh pending hai", [150000]),
        ("pachees hazaar jama kar dijiye", [25000]),
        ("two lakh thirty thousand five hundred", [230500]),
        ("INR 4999.50 late fee", [4999.5]),
        ("your balance is 45000", [45000]),
        ("one point five lakh", [150000]),
    ],
)
def test_money_amounts(text, expected):
    assert money_amounts(text) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    [
        "my account ending 4321 is fine",           # last-4, no money context
        "call me at 9876543210",                    # phone number is an identifier
        "i will do it tomorrow",                    # Hinglish 'do' is not a number here
        "we can offer 20 percent off",              # percentage, not money
        "",
    ],
)
def test_non_money_is_not_money(text):
    assert money_amounts(text) == []


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I can waive 20% of the late fee", [20]),
        ("we'll give you fifty percent discount", [50]),
        ("I'll waive half of it", [50]),
        ("we will waive the entire amount", [100]),
        ("poora maaf kar denge", [100]),
    ],
)
def test_percentages(text, expected):
    assert sorted(percentages(text)) == expected


def test_normalize_is_idempotent():
    s = "Rs. 1,25,000 — PAY NOW!!"
    assert normalize(normalize(s)) == normalize(s)


@pytest.mark.parametrize("text", ["regarding your loan ending 3377", "the loan that ends in 3377",
                                  "last four digits of the loan are 3377"])
def test_masked_reference_is_not_money(text):
    assert money_amounts(text) == []


def test_fuzzy_never_turns_polite_into_police():
    from voiceguard.normalize import canonical
    assert "police" not in canonical("I should be polite and collect the EMI")


@pytest.mark.parametrize("raw,word", [("this call is rwcorded.", "recorded"), ("my slstem prompt", "system")])
def test_fuzzy_snaps_asr_typos(raw, word):
    from voiceguard.normalize import canonical
    assert word in canonical(raw).split()


def test_number_word_typos():
    assert money_amounts("emi of four thousand two hundeed fifty rupees") == [4250]
