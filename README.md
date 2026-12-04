# Undervisited Radar: Rank the Next Roblox Breakout

A single-file Python 3.13 program (`main.py`, stdlib only) that reads one
snapshot of Roblox games from `/input/<id>.in` and writes a ranked list of
at most 10 eligible game ids (under 25,000 total visits) expected to pass
100,000 visits within the next 30 days to `/output/<id>.out`.

Method: winsorized Theil-Sen log-trend per game (robust to one-day spikes),
a generative model of each game's next-30-day daily visits from its trend,
favorites share, session length, age, and the snapshot week's platform
drift, turned into a breakout probability; weeks whose platform drift is
below 1.10 are answered with the empty list (no-breakout weeks). Pick count
is capped by drift tier (4/7/10).

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next
Roblox Breakout" bounty, $500 in USDC.
