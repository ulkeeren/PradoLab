"""Trading activity: when do trade bursts happen, how much of a burst feeds itself, and how far ahead can it be seen (TG-44).

- data: per-minute trade counts and last prices from the recorded trades, cached under ROOT/ml/activity.
- profile: intraday and weekly pattern, the funding-time event study, burst minutes.
- hawkes: exponential-kernel Hawkes process (self-exciting arrivals), EM fit, goodness of fit.
- acd: ACD(1,1), the GARCH of the time between trades.
- har: HAR forecasts of next-hour trade counts and of daily realized volatility, out of sample.
"""
