# Family 1: Per-Allocation Time-Series Features

## Notation

For a row (one allocation on one date):

- $r_k$ = `RET_k`, $k = 1,\dots,20$, with $k = 1$ the most recent day.
- $v_k$ = `SIGNED_VOLUME_k`, $k = 1,\dots,20$.
- $\varepsilon = 10^{-8}$.
- Available lags: $K = \{ k \in \{1,\dots,20\} : r_k \text{ observed} \}$, $\quad K_5 = K \cap \{1,\dots,5\}$.

Window statistics (NaNs skipped, population std, i.e. `ddof = 0`):

$$
\bar r_{K} = \frac{1}{|K|} \sum_{k \in K} r_k,
\qquad
\sigma_{K} = \sqrt{ \frac{1}{|K|} \sum_{k \in K} \big(r_k - \bar r_{K}\big)^2 } .
$$

Shorthand: $\sigma_{20} = \sigma_K$, $\quad \sigma_5 = \sigma_{K_5}$, $\quad \bar r_{20} = \bar r_K$, $\quad \bar r_5 = \bar r_{K_5}$.

---

## Features

**Z_RET_1**: yesterday's return in units of the allocation's own volatility

$$
Z_1 = \frac{r_1}{\sigma_{20} + \varepsilon}
$$

**SHARPE_5**: mean of the last 5 returns, volatility-scaled

$$
S_5 = \frac{\bar r_5}{\sigma_{20} + \varepsilon}
$$

**SHARPE_20**: mean of the last 20 returns, volatility-scaled

$$
S_{20} = \frac{\bar r_{20}}{\sigma_{20} + \varepsilon}
$$

**VOL_RATIO_5_20**: short-term vs long-term volatility

$$
\rho_{5,20} = \frac{\sigma_5 + \varepsilon}{\sigma_{20} + \varepsilon}
$$

**TREND_5**: signed efficiency ratio over 5 days

$$
E_5 = \frac{\sum_{k \in K_5} r_k}{\sum_{k \in K_5} |r_k| + \varepsilon} \;\in [-1, 1]
$$

**TREND_20**: signed efficiency ratio over 20 days

$$
E_{20} = \frac{\sum_{k \in K} r_k}{\sum_{k \in K} |r_k| + \varepsilon} \;\in [-1, 1]
$$

$|E| = 1$ iff all returns in the window share the same sign (pure trend). $E \approx 0$ when the moves cancel out (choppy).

**POS_FRAC_5**: share of up days among the last 5 (a missing value counts as "not up")

$$
P_5 = \frac{1}{5} \sum_{k=1}^{5} \mathbf 1\{ r_k > 0 \} \;\in \{0, 0.2, \dots, 1\}
$$

**RV_AGREE_5**: agreement between price direction and signed volume over the last 5 days

$$
A_5 = \frac{1}{|J|} \sum_{k \in J} \operatorname{sgn}(r_k)\, v_k,
\qquad
J = \{ k \le 5 : r_k \text{ and } v_k \text{ observed} \}
$$

$A_5 > 0$: volume tended to push in the same direction as the price move.
Since $v_1$ is missing on about 74% of rows, usually $J = \{2,\dots,5\}$.

---

## Properties

- All features except $A_5$ are **scale-invariant** in returns: multiplying every $r_k$ by $c > 0$ leaves them unchanged (up to $\varepsilon$). This makes low- and high-volatility allocations comparable.
- Each feature uses only the row's own window, so there is no cross-row or cross-date information and no leakage.