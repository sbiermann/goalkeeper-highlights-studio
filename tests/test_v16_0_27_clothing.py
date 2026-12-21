import numpy as np
from goalkeeper_highlights.keeper_appearance import _appearance_histogram, clothing_scores, clothing_visibility
from goalkeeper_highlights.keeper_identity import KeeperIdentity
from goalkeeper_highlights.models import Box


def setup_keeper(**cfg):
    frame = np.zeros((140, 180, 3), dtype=np.uint8)
    box = Box(20, 10, 60, 110, .95, 0, 1)
    frame[10:110, 20:60] = (0, 0, 255)
    anchor = _appearance_histogram(frame, box, include_socks=True)
    identity = KeeperIdentity(frame, box, cfg, 180, 140, reference_profile=anchor)
    return frame, box, anchor, identity


def with_blue_sock_pixels(frame, width):
    changed = frame.copy()
    # Central socks crop is x=30:50, y=88:104.
    changed[88:104, 30:30+width] = (255, 0, 0)
    return changed


def test_single_mild_colour_fluctuation_preserves_only_existing_track_briefly():
    frame, box, anchor, identity = setup_keeper()
    changed = with_blue_sock_pixels(frame, 10)
    scores = clothing_scores(anchor, _appearance_histogram(changed, box, include_socks=True))
    assert .40 <= scores[2] < .55
    assert identity.match(changed, [box], .32) is not None
    assert identity.last_match_reason == "clothing_fluctuation_existing_track"
    assert identity.last_clothing_confirmation == 0.
    assert not identity.clothing_references
    assert identity.match(changed, [box], .80) is None
    new_track = Box(20, 10, 60, 110, .95, 0, 2)
    assert identity.match(changed, [new_track], .84) is None
    assert identity.track_id == 1


def test_partial_visibility_preserves_only_matching_visible_garments():
    frame, box, _, identity = setup_keeper()
    occluder = Box(26, 88, 55, 116, .8, 0, 3)
    assert clothing_visibility(frame, box, [box, occluder]) == (True, True, False)
    assert identity.match(frame, [box, occluder], .1) is not None
    assert identity.last_match_reason == "clothing_unknown_existing_track"
    changed = frame.copy()
    changed[25:58, 20:60] = (255, 0, 0)
    assert identity.match(changed, [box, occluder], .2) is None
    assert identity.last_match_reason == "clothing_visible_mismatch"


def test_references_are_anchor_bounded_and_learned_only_from_confirmed_outfits():
    frame, box, anchor, identity = setup_keeper(clothing_reference_count=2)
    learned = with_blue_sock_pixels(frame, 3)
    assert identity.match(learned, [box], .1) is not None
    assert len(identity.clothing_references) == 1
    np.testing.assert_array_equal(identity.anchor_hist, anchor)
    changed = with_blue_sock_pixels(frame, 10)
    assert min(clothing_scores(anchor, _appearance_histogram(changed, box, include_socks=True))) < .55
    assert identity.match(changed, [box], .2) is not None
    assert identity.last_match_reason == "existing_track"
    assert len(identity.clothing_references) == 1
    # Source cut requires a complete fresh confirmation even with known clothes.
    identity.reset_tracking_state_for_new_source()
    assert identity.match(changed, [box], .3) is None
    np.testing.assert_array_equal(identity.anchor_hist, anchor)


def test_severe_visible_mismatch_refused_even_inside_grace():
    frame, box, _, identity = setup_keeper()
    assert identity.match(with_blue_sock_pixels(frame, 20), [box], .1) is None
    assert identity.last_match_reason == "clothing_visible_mismatch"


def test_edge_visibility_preserves_confirmed_identity():
    frame, _, _, identity = setup_keeper()
    occluder = Box(20, 10, 60, 110, .8, 0, 3)
    match = identity.match(frame, [identity.last_box, occluder], .1)
    assert match is not None and match.confidence >= .45
    assert identity.last_clothing_confirmation == 0.
    assert identity.match(frame, [identity.last_box, occluder], 6.) is None
