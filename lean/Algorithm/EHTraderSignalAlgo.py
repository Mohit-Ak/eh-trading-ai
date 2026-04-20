# QuantConnect LEAN algorithm skeleton
#
# Reads daily signals exported by `eh-trader` to /Lean/data/signals.csv
# and applies professional-style risk controls.
#
# This is a starting point: we will iterate on portfolio construction,
# drawdown guards, and execution assumptions.

from AlgorithmImports import *
import csv
import os
from datetime import datetime, date


class EHTraderSignalAlgo(QCAlgorithm):
    def Initialize(self):
        self.SetStartDate(2020, 1, 1)
        self.SetCash(100000)

        # Universe is driven by our external signal file
        self.signal_path = "/Lean/data/signals.csv"
        self.horizon_days_default = 5

        # Risk controls (initial)
        self.max_portfolio_drawdown = 0.10  # stop trading if >10% peak-to-trough
        self.max_position_weight = 0.10     # cap single name exposure
        self.min_confidence = 0.55

        self.peak_equity = self.Portfolio.TotalPortfolioValue
        self.trading_enabled = True

        self.symbols = {}
        self.current_signals = []

        # Run every day after market open
        self.Schedule.On(
            self.DateRules.EveryDay("SPY"),
            self.TimeRules.AfterMarketOpen("SPY", 10),
            self.DailyRebalance,
        )

        # Add a benchmark
        self.AddEquity("SPY", Resolution.Daily)

    def OnData(self, data: Slice):
        # Peak-to-trough drawdown guard
        equity = self.Portfolio.TotalPortfolioValue
        if equity > self.peak_equity:
            self.peak_equity = equity

        dd = 1.0 - equity / self.peak_equity if self.peak_equity > 0 else 0
        if dd >= self.max_portfolio_drawdown and self.trading_enabled:
            self.trading_enabled = False
            self.Log(f"Drawdown guard triggered: dd={dd:.2%}. Liquidating and stopping trades.")
            self.Liquidate()

    def _load_signals_for_today(self) -> list:
        if not os.path.exists(self.signal_path):
            self.Debug(f"No signals file at {self.signal_path}")
            return []

        today = self.Time.date()
        rows = []
        with open(self.signal_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                # date column: YYYY-MM-DD
                try:
                    d = datetime.strptime(r["date"], "%Y-%m-%d").date()
                except Exception:
                    continue
                if d != today:
                    continue

                try:
                    conf = float(r.get("confidence", "0") or 0)
                except Exception:
                    conf = 0

                if conf < self.min_confidence:
                    continue

                rows.append(r)

        # Prefer the overall winner + highest confidence
        rows.sort(key=lambda x: float(x.get("confidence", 0) or 0), reverse=True)
        return rows

    def DailyRebalance(self):
        if not self.trading_enabled:
            return

        signals = self._load_signals_for_today()
        if not signals:
            self.Debug("No signals for today")
            return

        # Convert signals into target weights.
        # Simple: equal weight across top picks, capped.
        picks = []
        for s in signals:
            sym = (s.get("symbol") or "").strip().upper()
            direction = (s.get("direction") or "").strip().upper()
            if not sym or direction not in ("UP", "DOWN"):
                continue
            picks.append((sym, direction, float(s.get("confidence", 0) or 0)))

        if not picks:
            return

        n = min(len(picks), 5)
        weight = min(1.0 / n, self.max_position_weight)

        # Ensure subscriptions exist
        for sym, _, _ in picks[:n]:
            if sym not in self.symbols:
                self.symbols[sym] = self.AddEquity(sym, Resolution.Daily).Symbol

        # Build targets
        targets = []
        for sym, direction, conf in picks[:n]:
            qc_sym = self.symbols[sym]
            w = weight if direction == "UP" else -weight
            targets.append(PortfolioTarget(qc_sym, w))

        self.SetHoldings(targets)
        self.Log("Rebalanced to signals: " + ", ".join([f"{p[0]}:{p[1]}({p[2]:.2f})" for p in picks[:n]]))
