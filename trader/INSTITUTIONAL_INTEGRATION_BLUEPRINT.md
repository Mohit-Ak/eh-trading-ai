# Institutional Integration Blueprint (v0.1)

## Objective
Integrate unstructured signals (news/filings/social) into the existing structured scan pipeline with leakage-safe validation and risk-aware deployment.

## Target Architecture
1. **Alpha Layer (Cross-Sectional Ranking)**
   - Base features: current technical/return features.
   - Text features: sentiment_mean/std, event_count, novelty_max, importance_sum, recency decay.
   - Model family: calibrated classifier + ranking score (phase 1), then learning-to-rank objective (phase 2).

2. **Decision/Risk Layer**
   - Confidence and uncertainty gates (reject low-quality predictions).
   - Portfolio constraints: max position, sector cap, turnover cap, minimum liquidity filter.
   - Cost-aware selection (expected edge net of cost).

## Data Integration Plan
- Keep `features_daily` as market features.
- Join `text_features_agg_daily` using point-in-time rule:
  - for trade date `t`, use text aggregates with `ts <= t` only.
- Add derived text columns into model frame in scan/backtest paths.
- Missing text -> neutral defaults + availability flags.

## Validation Protocol
- Expanding walk-forward with purged horizon.
- Compare:
  1) structured baseline
  2) structured + text
  3) structured + text + gating
- Metrics: AUC, Brier, ECE, top-N hit rate, net return after costs, turnover.

## Implementation Phases
### Phase 1 (now)
- Add leakage-safe text join utility.
- Add text feature columns in train/test frame.
- Add confidence gate and calibration checks.
- Report side-by-side metrics.

### Phase 2
- Replace objective with cross-sectional rank optimization.
- Add sector/beta-aware portfolio construction constraints.
- Add uncertainty bands/conformal filter.

## Immediate tasks
1. Create `feature_frame.py` builder for structured+text joins.
2. Wire builder into `scan.py` and backtest path.
3. Add ablation flags in CLI (`--use-text`, `--use-gating`).
4. Run backtest compare and publish results.
