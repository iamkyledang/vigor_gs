"""local_run.py: what counts as finished, and copying a complete Phase I only. No training, no GPU."""

import json

import pytest
import torch

import local_run


def checkpoint(model, iterations):
    (model / 'interface').mkdir(parents=True, exist_ok=True)
    torch.save({'iteration': iterations}, model / 'interface' / 'latest.pth')
    (model / 'config.json').write_text('{}')


def test_finished_needs_the_planned_method_in_results(tmp_path):
    model = tmp_path / 'full'
    model.mkdir()
    assert not local_run.finished(model, 'full', 3000)
    (model / 'results.json').write_text(json.dumps({'ours_2000': {}}))  # another schedule
    assert not local_run.finished(model, 'full', 3000)
    (model / 'results.json').write_text(json.dumps({'ours_3000': {}}))
    assert local_run.finished(model, 'full', 3000)
    no_separation = tmp_path / 'no_separation'
    no_separation.mkdir()
    (no_separation / 'results.json').write_text(json.dumps({'direct_3000': {}}))  # no Phase II: direct render
    assert local_run.finished(no_separation, 'no_separation', 3000)
    (model / 'results.json').write_text('{broken')
    assert not local_run.finished(model, 'full', 3000)


def test_only_a_complete_phase_one_is_copied(tmp_path, monkeypatch):
    trained = []
    monkeypatch.setattr('train.main', lambda argv: (trained.append(argv), checkpoint(tmp_path / 'full', 3000)))
    checkpoint(tmp_path / 'full', 1200)  # interrupted Phase I of the source
    local_run.ensure_copied_phase_one('3dfront', 'pure_fresnel', 'full', tmp_path, 3000, 2)
    assert len(trained) == 1 and '--only_interface' in trained[0]  # the source was resumed first
    assert local_run.phase_one_complete(tmp_path / 'pure_fresnel', 3000)

    checkpoint(tmp_path / 'static_reflection', 1200)  # a stale, incomplete copy is replaced
    local_run.ensure_copied_phase_one('3dfront', 'static_reflection', 'full', tmp_path, 3000, 2)
    assert len(trained) == 1  # the source is complete now: no training
    assert local_run.phase_one_complete(tmp_path / 'static_reflection', 3000)


def test_a_scene_keeps_one_schedule(tmp_path):
    local_run.check_plan(tmp_path / 'vsgd', 5500, 2)
    local_run.check_plan(tmp_path / 'vsgd', 5500, 2)  # same plan: fine
    with pytest.raises(SystemExit):
        local_run.check_plan(tmp_path / 'vsgd', 3000, 2)
