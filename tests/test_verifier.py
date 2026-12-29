from peoplelens.agent.verifier import verify

RESULTS = [{"rows": [{"pct_any_intent": 36.84, "n": 632298, "eei": 72.97}]}]


def test_rounded_numbers_pass():
    v = verify(["36.8% of 632,298 people; EEI 73"], RESULTS)
    assert v["ok"], v


def test_invented_number_fails():
    v = verify(["About 41.2% want to leave"], RESULTS)
    assert not v["ok"] and v["unsupported"] == ["41.2"]


def test_item_codes_and_year_ignored():
    assert verify(["In 2024, Q13 and Q16_2 were asked"], RESULTS)["ok"]


def test_wrong_rounding_fails():
    assert not verify(["36.9%"], RESULTS)["ok"]  # 36.84 rounds to 36.8, not 36.9


def test_numbers_from_question_allowed():
    assert verify(["the top 5 agencies"], RESULTS, question="Show the top 5 agencies")["ok"]
