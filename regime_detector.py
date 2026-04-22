"""
HMM Regime Detection for XAUUSD Trading.

Uses Hidden Markov Model (hmmlearn) to detect 3 market regimes:
  - TRENDING:  Moderate volatility, clear direction → best for strategy
  - RANGING:   Low volatility, sideways → skip trading
  - VOLATILE:  High volatility, erratic → trade with caution or skip

Features extracted from 15m OHLCV:
  1. Log returns
  2. Rolling volatility (std of log returns, window=20)
  3. High-Low range % of close (intrabar volatility)
"""

import numpy as np
import pandas as pd
import warnings


class RegimeDetector:
    def __init__(self, n_states=3, lookback=500, retrain_interval=100):
        """
        Args:
            n_states:         Number of HMM states (default 3: trending/ranging/volatile)
            lookback:         Number of bars to train on
            retrain_interval: Retrain every N bars (for live bot)
        """
        self.n_states = n_states
        self.lookback = lookback
        self.retrain_interval = retrain_interval
        self.model = None
        self._bar_count = 0
        self._regime_map = {}  # HMM state index -> regime label
        self._fitted = False

    # ─── Feature Extraction ──────────────────────────────────

    @staticmethod
    def _extract_features(df: pd.DataFrame) -> np.ndarray:
        """Extract features from OHLCV data for HMM.
        Returns array of shape (N, 4):
          [log_return, rolling_vol, hl_range_pct, directional_consistency]
        """
        close = df['close'].values.astype(float)
        high = df['high'].values.astype(float)
        low = df['low'].values.astype(float)

        # Feature 1: Log returns
        log_returns = np.diff(np.log(close))

        # Feature 2: Rolling volatility (std of log returns, window=20)
        vol_window = 20
        volatility = pd.Series(log_returns).rolling(vol_window).std().values

        # Feature 3: High-Low range as % of close
        hl_range = (high[1:] - low[1:]) / close[1:] * 100

        # Feature 4: Directional consistency (abs(mean of sign) over window)
        #   Trending: most returns same sign → high consistency (~0.6-1.0)
        #   Ranging:  alternating signs → low consistency (~0.0-0.3)
        signs = np.sign(log_returns)
        dir_consistency = pd.Series(signs).rolling(vol_window).apply(
            lambda x: abs(x.mean()), raw=True
        ).values

        # Trim to valid data (after rolling window fills)
        start = vol_window
        features = np.column_stack([
            log_returns[start:],
            volatility[start:],
            hl_range[start:],
            dir_consistency[start:]
        ])

        # Remove NaN rows
        mask = ~np.isnan(features).any(axis=1)
        return features[mask]

    # ─── Model Training ──────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> bool:
        """Fit HMM on historical OHLCV data.
        Returns True if successful.
        """
        from hmmlearn.hmm import GaussianHMM

        features = self._extract_features(df)
        if len(features) < 50:
            return False

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model = GaussianHMM(
                    n_components=self.n_states,
                    covariance_type="full",
                    n_iter=100,
                    random_state=42,
                )
                self.model.fit(features)

            self._label_regimes(features)
            self._fitted = True
            return True
        except Exception as e:
            self.model = None
            self._fitted = False
            return False

    def _label_regimes(self, features: np.ndarray):
        """Map HMM state indices to human-readable regime labels.
        Uses both volatility (feature[1]) and directional consistency (feature[3]):
          TRENDING:  moderate/high vol + high directional consistency
          RANGING:   low vol + low directional consistency
          VOLATILE:  high vol + low directional consistency (erratic)
        """
        states = self.model.predict(features)

        state_stats = {}
        for s in range(self.n_states):
            mask = states == s
            if mask.sum() > 0:
                mean_vol = np.mean(features[mask, 1])
                mean_dir = np.mean(features[mask, 3])  # directional consistency
                state_stats[s] = (mean_vol, mean_dir)
            else:
                state_stats[s] = (0.0, 0.0)

        if self.n_states == 3:
            # Score each state: trending score = directional / (vol + 1e-8)
            # Higher score = more directional relative to volatility
            # Sort by volatility first, then use directional to disambiguate
            sorted_by_vol = sorted(state_stats, key=lambda s: state_stats[s][0])

            # Lowest vol → RANGING (sideways, low movement)
            # Among the two higher-vol states:
            #   higher directional consistency → TRENDING
            #   lower directional consistency → VOLATILE
            self._regime_map = {sorted_by_vol[0]: "RANGING"}

            high_states = sorted_by_vol[1:]
            if state_stats[high_states[0]][1] >= state_stats[high_states[1]][1]:
                self._regime_map[high_states[0]] = "TRENDING"
                self._regime_map[high_states[1]] = "VOLATILE"
            else:
                self._regime_map[high_states[0]] = "VOLATILE"
                self._regime_map[high_states[1]] = "TRENDING"

        elif self.n_states == 2:
            sorted_by_vol = sorted(state_stats, key=lambda s: state_stats[s][0])
            self._regime_map = {
                sorted_by_vol[0]: "RANGING",
                sorted_by_vol[1]: "TRENDING",
            }
        else:
            for i, s in enumerate(sorted(state_stats, key=lambda s: state_stats[s][0])):
                self._regime_map[s] = f"STATE_{i}"

    # ─── Prediction ──────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> str:
        """Predict current market regime from recent OHLCV data.
        Returns: 'TRENDING', 'RANGING', 'VOLATILE', or 'UNKNOWN'
        """
        if self.model is None:
            return "UNKNOWN"

        features = self._extract_features(df)
        if len(features) == 0:
            return "UNKNOWN"

        try:
            states = self.model.predict(features)
            return self._regime_map.get(states[-1], "UNKNOWN")
        except Exception:
            return "UNKNOWN"

    def predict_proba(self, df: pd.DataFrame) -> dict:
        """Get probability distribution over regimes for the current bar.
        Returns dict like {'TRENDING': 0.7, 'RANGING': 0.2, 'VOLATILE': 0.1}
        """
        if self.model is None:
            return {}

        features = self._extract_features(df)
        if len(features) == 0:
            return {}

        try:
            proba = self.model.predict_proba(features)
            last_proba = proba[-1]
            return {
                self._regime_map.get(i, f"STATE_{i}"): float(last_proba[i])
                for i in range(self.n_states)
            }
        except Exception:
            return {}

    def fit_predict(self, df: pd.DataFrame) -> str:
        """Fit model if needed (periodic retrain) and predict current regime.
        For use in live bot — auto-retrains every retrain_interval calls.
        """
        self._bar_count += 1

        if self.model is None or self._bar_count % self.retrain_interval == 0:
            recent = df.tail(self.lookback) if len(df) > self.lookback else df
            if not self.fit(recent):
                return "UNKNOWN"

        return self.predict(df)

    # ─── Walk-Forward for Backtesting ────────────────────────

    def get_regime_series(self, df: pd.DataFrame) -> pd.Series:
        """Walk-forward regime prediction for backtesting (no look-ahead).

        1. Train on first `lookback` bars
        2. Predict next `retrain_interval` bars
        3. Retrain on latest `lookback` bars
        4. Repeat until end

        Returns pd.Series of regime labels aligned with df.index.
        """
        from hmmlearn.hmm import GaussianHMM

        n = len(df)
        regimes = ["UNKNOWN"] * n

        if n < self.lookback:
            return pd.Series(regimes, index=df.index)

        # Walk-forward loop
        train_end = self.lookback
        while train_end <= n:
            train_start = max(0, train_end - self.lookback)
            train_df = df.iloc[train_start:train_end]

            if self.fit(train_df):
                # Predict from train_end forward (up to next retrain)
                predict_end = min(train_end + self.retrain_interval, n)
                # Use train data + new data for prediction context
                predict_df = df.iloc[train_start:predict_end]
                features = self._extract_features(predict_df)

                if len(features) > 0:
                    try:
                        states = self.model.predict(features)
                        # Map features back to df indices
                        # Features lose (1 + vol_window) bars from start
                        feat_offset = len(predict_df) - len(features)
                        for j, state in enumerate(states):
                            idx = train_start + feat_offset + j
                            if train_end - 1 <= idx < predict_end:
                                regimes[idx] = self._regime_map.get(state, "UNKNOWN")
                    except Exception:
                        pass

            train_end += self.retrain_interval

        return pd.Series(regimes, index=df.index)

    # ─── Utilities ───────────────────────────────────────────

    def get_state_stats(self, df: pd.DataFrame) -> dict:
        """Get statistics for each regime state (for analysis/debugging).
        Returns dict of {regime_label: {count, pct, mean_vol, mean_abs_ret}}
        """
        if self.model is None:
            return {}

        features = self._extract_features(df)
        if len(features) == 0:
            return {}

        try:
            states = self.model.predict(features)
            stats = {}
            total = len(states)

            for s in range(self.n_states):
                mask = states == s
                label = self._regime_map.get(s, f"STATE_{s}")
                count = int(mask.sum())
                stats[label] = {
                    "count": count,
                    "pct": round(count / total * 100, 1),
                    "mean_vol": round(float(np.mean(features[mask, 1])), 6) if count > 0 else 0,
                    "mean_abs_ret": round(float(np.mean(np.abs(features[mask, 0]))), 6) if count > 0 else 0,
                    "mean_hl_range": round(float(np.mean(features[mask, 2])), 4) if count > 0 else 0,
                    "mean_dir_consistency": round(float(np.mean(features[mask, 3])), 4) if count > 0 else 0,
                }
            return stats
        except Exception:
            return {}

    @property
    def is_fitted(self):
        return self._fitted and self.model is not None
