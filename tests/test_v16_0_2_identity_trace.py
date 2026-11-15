import csv
import json
from pathlib import Path

import numpy as np

from goalkeeper_highlights.detection import Box, KeeperIdentity, PERSON_CLASS
from goalkeeper_highlights.diagnostics import create_debug_package


def test_identity_rankings_include_score_components_without_changing_match():
    frame = np.full((80, 160, 3), 100, dtype=np.uint8)
    initial = Box(10., 10., 22., 45., 0.9, PERSON_CLASS, 1)
    keeper = KeeperIdentity(frame, initial, {}, 160, 80)
    result = keeper.match(frame, [initial], 1.0)
    assert result is not None and result.box.track_id == 1
    assert keeper.last_ranked_candidates[0]['track_id'] == 1
    assert 'reference_colour' in keeper.last_ranked_candidates[0]
    assert keeper.match(frame, [], 2.0) is None
    assert keeper.last_ranked_candidates == []
    assert keeper.last_match_reason == 'no_persons'


class FakeStore:
    def checkpoint(self):
        pass

    def get_state(self, key, default=None):
        if key == 'keeper_identity_trace':
            return [{'timestamp': 613.52, 'identity_source': 'provisional',
                     'top_candidates': [{'track_id': 7, 'score': 0.7}],
                     'emitted_candidates': []}]
        return default

    def keeper_identity_timeline(self):
        return []

    def ball_detection_gaps(self):
        return []

    def recovery_observations(self):
        return []


def test_debug_export_includes_identity_decision_trace(tmp_path):
    create_debug_package(tmp_path, [], {}, {}, {}, FakeStore())
    output = tmp_path / 'debug'
    payload = json.loads((output / 'keeper_identity_decision_trace.json').read_text(encoding='utf-8'))
    assert payload[0]['top_candidates'][0]['track_id'] == 7
    with (output / 'keeper_identity_decision_trace.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]['identity_source'] == 'provisional'
    assert json.loads(rows[0]['top_candidates'])[0]['score'] == 0.7
