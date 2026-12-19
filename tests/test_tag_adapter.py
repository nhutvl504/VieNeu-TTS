from vieneu_utils.tag_adapter import plan, clean_text, STATE_TAGS, DEFAULT_STATE


def test_event_tags_map_to_native_tokens():
    p = plan("-- [chuckles] Tưởng chú đi luôn rồi chứ!")
    u = p.units[0]
    assert u.is_dialogue
    assert "[cười]" in u.text and "chuckles" not in u.text
    assert u.events == ["chuckles"]
    assert plan("[sighs] Lúc đầu thì giận lắm.").units[0].text.startswith("[thở dài]")
    assert "[hắng giọng]" in plan("[clears throat] Được rồi.").units[0].text


def test_native_vietnamese_tags_pass_through():
    assert "[cười]" in plan("Haha [cười] vui quá.").units[0].text


def test_state_tag_never_spoken_and_carries_within_line():
    p = plan("-- [thoughtful] Dạ, con đi làm được hai tuần rồi. Lương chẳng cao. [happy] Quan trọng là bình yên.")
    assert all("[" not in u.text for u in p.units)
    assert (p.units[0].rate, p.units[0].temperature) == STATE_TAGS["thoughtful"]
    assert (p.units[1].rate, p.units[1].temperature) == STATE_TAGS["thoughtful"]  # tiep tuc den khi doi tag
    assert (p.units[2].rate, p.units[2].temperature) == STATE_TAGS["happy"]


def test_state_resets_each_line():
    p = plan("[happy] Vui quá.\nBình thường thôi.")
    assert (p.units[1].rate, p.units[1].temperature) == DEFAULT_STATE


def test_breath_tag_sets_pause_and_flag():
    u = plan("-- [inhales deeply] Chà, trà thơm quá!").units[0]
    assert u.breath and u.pause_before >= 0.5 and "inhales" not in u.text
    u2 = plan("[pauses] Rồi sao nữa.").units[0]
    assert u2.pause_before > 0 and not u2.breath


def test_unknown_tag_removed_and_reported():
    p = plan("[mysterious] Xin chào.")
    assert p.removed == ["mysterious"]
    assert p.units[0].text == "Xin chào."


def test_title_is_first_unit_and_dialogue_marker_stripped():
    p = plan("Một câu.\n-- Hai câu.", title="Tiêu đề")
    assert p.units[0].text == "Tiêu đề"
    assert [u.is_dialogue for u in p.units] == [False, False, True]
    assert not p.units[2].text.startswith("-")


def test_sentence_split_matches_punctuation():
    p = plan("Một. Hai? Ba! Bốn:")
    assert [u.text for u in p.units] == ["Một.", "Hai?", "Ba!", "Bốn:"]


def test_clean_text():
    t, removed = clean_text("[happy] Chào [chuckles] bạn [xyz]!")
    assert "[" not in t.replace("[cười]", "") and "[cười]" in t and removed == ["xyz"]


def test_unit_records_active_state_name():
    p = plan("[thoughtful] Một. [happy] Hai.\nBa.")
    assert [u.state for u in p.units] == ["thoughtful", "happy", None]
