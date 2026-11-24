import pytest

from chibi_asr.text import display_target, eval_form, kana_target, mora_starts


def test_eval_form_counts_number_spellings_as_the_same():
    assert eval_form("会議は30分、3,500円です。") == eval_form("会議は三十分三千五百円です")
    assert eval_form("1.5倍") == eval_form("一点五倍")
    assert eval_form("50%") == eval_form("五十パーセント")


def test_display_target_keeps_what_the_model_writes():
    assert display_target("（拍手）こんにちは!!「ありがとう」") == "こんにちは！ありがとう"
    assert display_target("Hello  World、ＡＢＣ　です") == "Hello World、ABCです"
    assert display_target("3,500円と1.5倍") == "3500円と1.5倍"


def test_mora_starts():
    assert mora_starts("キャット") == [0, 2, 3]
    assert mora_starts("ンー") == [0, 1]
    assert mora_starts("トーキョー") == [0, 1, 2, 4]
    with pytest.raises(ValueError):
        mora_starts("ッー")
    with pytest.raises(ValueError):
        mora_starts("カa")


def test_kana_target_drops_marks_and_keeps_the_question():
    assert kana_target("ソ'ーデス/カ'", "そうですか?") == "ソーデスカ？"
    assert kana_target("ハ'イ_ソ'ーデス", "はい、そうです") == "ハイ_ソーデス"
