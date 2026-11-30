from lcf.asr.sherpa_transducer import tokens_to_words


def test_subword_tokens_group_into_words_with_times():
    toks = [" A", "fter", " ear", "ly", " n", "ight"]
    ts = [0.48, 0.56, 0.96, 1.04, 1.28, 1.36]
    w = tokens_to_words(toks, ts, t_offset=10.0, audio_end_s=2.0)
    assert [x.w for x in w] == ["After", "early", "night"]
    assert w[0].t0 == 10.48 and w[0].t1 == 10.96          # ends where the next word starts
    assert w[2].t1 <= 12.0 and w[2].t1 > w[2].t0           # last word capped at audio end


def test_first_token_without_space_starts_a_word():
    w = tokens_to_words(["Hi", ","], [0.1, 0.2], 0.0, 1.0)
    assert [x.w for x in w] == ["Hi,"]
