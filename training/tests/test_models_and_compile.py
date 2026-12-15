"""Tests for embedder contract, class balancing, eML heads, GBT rejection, and compile gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from blindfold_contracts import model_spec
from blindfold_mock_eml.head import SquareHead
from blindfold_training.compile_check import EML_MAX_LAYER_VALUES, check_eml_compatibility
from blindfold_training.embedder import (
    CachedEmbedder,
    DeterministicHashEmbedder,
    verify_embedder_contract,
)
from blindfold_training.models import (
    LinearClassifier,
    NonShippableModelError,
    PlaintextGbtBaseline,
    SquareMlpClassifier,
    TrainHyperparams,
    TwoLayerSquareMlpClassifier,
    apply_class_balancing,
    train_head,
)
from blindfold_training.types import ClassBalancingStrategy, CompileStatus, HeadKind


def _synthetic_dataset(n: int = 120) -> tuple[np.ndarray, np.ndarray]:
    embedder = DeterministicHashEmbedder()
    texts: list[str] = []
    labels: list[int] = []
    for i in range(n):
        if i % 4 == 0:
            texts.append(f"urgent verify bank password click phishing link {i}")
            labels.append(1)
        else:
            texts.append(f"team quarterly project meeting agenda notes {i}")
            labels.append(0)
    return embedder.encode(texts), np.array(labels, dtype=np.int64)


def test_embedder_contract_and_disk_cache(tmp_path: Path) -> None:
    stub = DeterministicHashEmbedder()
    with pytest.raises(ValueError, match="Embedder version mismatch"):
        verify_embedder_contract(stub)
    verify_embedder_contract(stub, allow_test_stub=True)

    contract_stub = DeterministicHashEmbedder(embedder_version=model_spec.EMBEDDER_VERSION)
    verify_embedder_contract(contract_stub)

    cache_dir = tmp_path / "cache"
    cached = CachedEmbedder(stub, cache_dir)
    texts = ["hello world", "urgent verify account"]
    v1 = cached.encode(texts)
    v2 = cached.encode(texts)
    assert v1.shape == (2, model_spec.EMBEDDING_DIM)
    assert np.allclose(v1, v2)
    assert np.allclose(np.linalg.norm(v1, axis=1), 1.0, atol=1e-5)
    assert len(list(cache_dir.glob("embeddings-*.npy"))) == 1

    # Different embedder class must never collide in cache even if embedder_version matches.
    class _OtherEmbedder(DeterministicHashEmbedder):
        pass

    other_cached = CachedEmbedder(
        _OtherEmbedder(embedder_version=stub.embedder_version), cache_dir
    )
    other_cached.encode(texts)
    assert len(list(cache_dir.glob("embeddings-*.npy"))) == 2


def test_class_balancing_strategies() -> None:
    x, y = _synthetic_dataset(80)  # 20 pos, 60 neg
    w = np.ones(len(y), dtype=np.float64)

    _, y_cw, w_cw = apply_class_balancing(x, y, w, ClassBalancingStrategy.CLASS_WEIGHTS)
    assert np.sum(w_cw[y_cw == 1]) == pytest.approx(np.sum(w_cw[y_cw == 0]))

    x_os, y_os, _ = apply_class_balancing(
        x, y, w, ClassBalancingStrategy.STRATIFIED_OVERSAMPLE, seed=7
    )
    assert int(np.sum(y_os == 1)) == int(np.sum(y_os == 0))
    assert len(x_os) == 120


def test_square_mlp_exports_to_mock_eml_square_head(tmp_path: Path) -> None:
    x, y = _synthetic_dataset(120)
    params = TrainHyperparams(epochs=15, batch_size=32, seed=42)
    model = train_head(HeadKind.SQUARE_MLP, x, y, hyperparams=params)
    assert isinstance(model, SquareMlpClassifier)

    weights_file = tmp_path / "weights.json"
    model.save_weights(weights_file)
    loaded_head = SquareHead.from_json(weights_file)
    direct_head = model.to_square_head()

    logits = model.predict_logits(x[:5])
    for i in range(5):
        feat = x[i].tolist()
        assert loaded_head.logit(feat) == pytest.approx(float(logits[i]), abs=1e-9)
        assert direct_head.logit(feat) == pytest.approx(float(logits[i]), abs=1e-9)

    # Static eML check passes for SquareMLP, Linear, and 2-layer SquareMLP.
    res = check_eml_compatibility(model, require_mlir=False)
    assert res.static_ok is True
    assert res.passed is True
    assert res.max_layer_values <= EML_MAX_LAYER_VALUES


def test_linear_and_two_layer_heads_train_and_pass_static_check() -> None:
    x, y = _synthetic_dataset(80)
    params = TrainHyperparams(epochs=10, batch_size=32, seed=1)

    lin = train_head(HeadKind.LINEAR, x, y, hyperparams=params)
    assert isinstance(lin, LinearClassifier)
    assert check_eml_compatibility(lin, require_mlir=False).passed is True

    mlp2 = train_head(HeadKind.SQUARE_MLP_2LAYER, x, y, hyperparams=params)
    assert isinstance(mlp2, TwoLayerSquareMlpClassifier)
    assert check_eml_compatibility(mlp2, require_mlir=False).passed is True


def test_gbt_plaintext_baseline_cannot_be_exported_or_compiled() -> None:
    x, y = _synthetic_dataset(80)
    params = TrainHyperparams(gbt_estimators=10, seed=1)
    gbt = train_head(HeadKind.PLAINTEXT_GBT, x, y, hyperparams=params)
    assert isinstance(gbt, PlaintextGbtBaseline)
    assert gbt.head_kind.is_shippable is False
    assert gbt.predict_logits(x[:4]).shape == (4,)

    with pytest.raises(NonShippableModelError):
        gbt.to_weights_dict()

    compile_res = check_eml_compatibility(gbt, require_mlir=False)
    assert compile_res.passed is False
    assert compile_res.static_ok is False
    assert compile_res.status is CompileStatus.REJECTED


def test_compile_gate_rejects_oversized_layer_and_respects_require_mlir() -> None:
    # 100 hidden units * 384 dims = 38,400 > 32,768 eML layer value limit
    oversized = SquareMlpClassifier(
        w1=np.zeros((100, model_spec.EMBEDDING_DIM), dtype=np.float64),
        b1=np.zeros(100, dtype=np.float64),
        w2=np.zeros(100, dtype=np.float64),
        b2=0.0,
    )
    res = check_eml_compatibility(oversized, require_mlir=False)
    assert res.passed is False
    assert res.static_ok is False
    assert "32768" in res.detail

    valid = SquareMlpClassifier(
        w1=np.zeros((32, model_spec.EMBEDDING_DIM), dtype=np.float64),
        b1=np.zeros(32, dtype=np.float64),
        w2=np.zeros(32, dtype=np.float64),
        b2=0.0,
    )
    strict_res = check_eml_compatibility(valid, require_mlir=True)
    # In CI without belfort-ml installed, require_mlir=True fails cleanly.
    if strict_res.status is CompileStatus.SKIPPED_UNAVAILABLE:
        assert strict_res.passed is False
    else:
        assert strict_res.status is CompileStatus.ACCEPTED
        assert strict_res.passed is True
