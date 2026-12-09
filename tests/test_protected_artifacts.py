"""The frozen model package and the original preprocessing artifacts must never change. Hashes recorded on 2026-12-03,
before the cold-start / simulator work, with sha256sum."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = {
    "output fusion lekhra/cyberia_behavior_model/model.pt": "71e2640bb113120ca4aab92bddd9718bd89fb7eb7459b686c50d0432ddd27815",
    "output fusion lekhra/cyberia_behavior_model/scales.npz": "679da9b53c22e7cc7f4a4154c7a8fb342c1562dd5ce6abe6d69f51a0b54b173d",
    "output fusion lekhra/cyberia_behavior_model/config.json": "9c78223eeefa40ff50690f87bd4ceccf310a88281b1dbd3c835c199698752ce3",
    "output fusion lekhra/cyberia_behavior_model/inference.py": "0f561e0f20bfa016511255a5d6f953b50440a7a39ebd2c83cce4eac7bc676111",
    "output fusion lekhra/cyberia_behavior_model/user_context.csv": "2efd6d6d5c4445761186da9282012c9e2e326b26a0baec45cac597524325d755",
    "notebooks_preprocessing/logon/authentication_event_feature_spec.json": "174f9ef45dbd66df717145a08b9b8da0e17e83d99c836cdfb4f91d1307f94313",
    "notebooks_preprocessing/mail/email_event_feature_spec.json": "f89efeffcb94d68bb19681028cf2b6c1d6673c7e2ff8253afcc76f78732a6b61",
    "notebooks_preprocessing/file/preprocessing_config.json": "be5cb1a6a98b95c5c92c2ef776bb7fa66722e201891af74adbd4cff94883f8df",
    "notebooks_preprocessing/device/sequences.json": "58aae58ff6fcae4f966f52d70366c8900b2aaa46efca0a51b04cd5e3b9e8e4a5",
    "notebooks_preprocessing/logon/user_logoff_causal_profiles.parquet": "fedb5dc55eb587c0ed4f269a844242d1d50fe7aba0de2e0cd5cfbae2b59c014d",
    "notebooks_preprocessing/logon/user_logon_profiles (1).parquet": "90b6a3ac3c0e13fd993a026c9e66af529d3a677d55d73e537f9be91028733b44",
    "notebooks_preprocessing/file/encoding.py": "329677c834a883f878dd047a3531e8e722c810a89b963f78605e605812c563bb",
    "notebooks_preprocessing/file/features.py": "ef243236882bfbdb2d299dd660c73e473bcef9001367171b1c7092fe2296157c",
    "notebooks_preprocessing/file/preprocessor.py": "0ce1dedb76d10d760fdf76d93e1c12d2a81859cc37f33641de782589a0f12913",
    "notebooks_preprocessing/device/01_devicesequences_v3.ipynb": "d0b1fe8055fcfba994f94f7c1f397a258b867bdd26dbcc7a135aeecfe945e427",
    "notebooks_preprocessing/mail/email_preprocessing_events_causal.ipynb": "04101924c2afec790eb0059cb47327df34ae10be0cd2e632355b926c85d7cd25",
    "notebooks_preprocessing/fusion/fusion-mel-sequences.ipynb": "b3d96ed9702d91eadc7acdc8c840b52bff7cd696a6ddcd57d718d9392bba5b45",
    "notebooks_preprocessing/http/http-events-causal-pipeline-http-events-causal.ipynb": "4807cf808a3cdb89e1b5a27a372b3656ff6cae27356afea14235f7eef6cab4fb",
    "notebooks_preprocessing/logon/logonn-preprocessing (9).ipynb": "0a7d4c211cc0d54e4d0523ff0c99ecf98b97091285e98adff273dd98a9f7ce4e",
}


@pytest.mark.parametrize("rel", sorted(PROTECTED))
def test_protected_artifact_unchanged(rel):
    p = ROOT / rel
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert h == PROTECTED[rel], f"{rel} was modified"
