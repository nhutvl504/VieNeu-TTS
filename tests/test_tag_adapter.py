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



def test_prosody_tags_set_pitch_gain_and_split_mid_sentence():
    from vieneu_utils.tag_adapter import PROSODY_TAGS
    p = plan("[warmly] Giữa đám đông, ôm chầm lấy anh, [softly] thì thầm: Anh về rồi.")
    assert [u.state for u in p.units][:2] == ["warmly", "softly"]
    assert p.units[0].text.endswith("anh,") and p.units[1].text.startswith("thì thầm")
    assert (p.units[1].pitch_st, p.units[1].gain_db) == PROSODY_TAGS["softly"][2:]
    assert p.removed == []


def test_gasps_is_breath_of_kind_gasp_and_laughing_keeps_event_and_prosody():
    u = plan("[gasps] Đột nhiên!").units[0]
    assert u.breath and u.breath_kind == "gasp" and u.pitch_st > 0
    v = plan("[laughing] Nhóm bạn cười vang.").units[0]
    assert "[cười]" in v.text and v.state == "laughing" and v.pitch_st > 0
