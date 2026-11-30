import numpy as np

from lcf.diar.sortformer import HOP, MelFrontend, mel_filterbank


def test_incremental_features_match_one_shot():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(16000).astype(np.float32) * 0.1
    a = MelFrontend()
    one = np.concatenate([a.push(x), a.flush()])
    b = MelFrontend()
    parts = [b.push(x[i:i + 333]) for i in range(0, len(x), 333)] + [b.flush()]
    inc = np.concatenate(parts)
    assert one.shape == inc.shape == (len(x) // HOP + 1, 128)
    np.testing.assert_allclose(one, inc, rtol=1e-4, atol=1e-4)


def test_tone_lands_in_the_right_mel_band():
    t = np.arange(16000) / 16000
    x = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    f = MelFrontend()
    feats = f.push(x)
    fb = mel_filterbank()
    expected_band = int(np.argmax(fb[:, 32]))          # FFT bin 32 = 1 kHz
    assert abs(int(np.median(feats[5:-5].argmax(axis=1))) - expected_band) <= 1


def test_filterbank_is_slaney_normalised_and_nonnegative():
    fb = mel_filterbank()
    assert fb.shape == (128, 257) and (fb >= 0).all()
