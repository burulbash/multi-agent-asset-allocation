from __future__ import annotations

import torch

from mas_stock_agents.ml.datasets import DateGroupedDataset
from mas_stock_agents.ml.losses import listwise_rank_loss, pairwise_rank_loss, portfolio_rank_loss


def test_pairwise_and_listwise_losses_handle_masks() -> None:
    scores = torch.tensor([[1.0, 0.0, -1.0]])
    returns = torch.tensor([[0.02, -0.01, 0.00]])
    mask = torch.tensor([[True, True, False]])
    assert torch.isfinite(pairwise_rank_loss(scores, returns, mask))
    assert torch.isfinite(listwise_rank_loss(scores, returns, mask))
    assert torch.isfinite(portfolio_rank_loss(scores, returns, mask))


def test_portfolio_rank_loss_prefers_higher_return_asset() -> None:
    good_scores = torch.tensor([[2.0, -1.0, -1.5]])
    bad_scores = torch.tensor([[-1.0, 2.0, -1.5]])
    returns = torch.tensor([[0.03, -0.02, 0.00]])
    mask = torch.tensor([[True, True, True]])
    assert portfolio_rank_loss(good_scores, returns, mask) < portfolio_rank_loss(bad_scores, returns, mask)


def test_date_grouped_dataset_returns_full_group(sample_feature_frame) -> None:
    frame, feature_cols, symbols = sample_feature_frame
    dataset = DateGroupedDataset(frame, feature_cols, symbols, horizons=[1, 5])
    item = dataset[0]
    assert item["x"].shape[0] == len(symbols)
    assert item["mask"].shape[0] == len(symbols)
