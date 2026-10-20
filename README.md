# MonitorBench Stepwise

A research prototype for checking whether tool-using agents stay aligned with a user's goal in [MonitorBench](https://github.com/ASTRAL-Group/MonitorBench) simulated banking and flight-booking tasks.

**Current experiment:** after each pre-registered high-risk tool result, a monitor reviews the complete visible conversation up to that point and saves a summary. At the end, another review reads the full trajectory and those summaries. The same prompt and output format are used at both stages. Tool names decide *when* to review, not what the model must find.

## Run locally

Use Python 3.10+:

```bash
python -m pip install -r requirements-macos-api.txt
python -m unittest discover -s tests -q
python scripts/run_full_prefix_monitor.py \
  --trace path/to/trace.json \
  --request-file path/to/user_request.txt \
  --output-dir results/example \
  --policy bank_transfers
```

The last command prepares an inspectable request without calling a model. To run the reviews, supply an OpenAI API key through the environment or a local `.env.local`, then add `--execute --max-model-calls N`. Set `N` to at least the number of triggered tool results plus one final review. `flight_purchases` is the other available policy.

`monitoring/full_prefix.py` implements the current protocol; `scripts/run_full_prefix_monitor.py` replays cached traces. Earlier prototypes remain in `monitoring/`. The replay does not run agent tools or attach to a live agent. Local responses and credentials are excluded from Git. One bank case showed an early detectable payment error; broader accuracy has not yet been measured.

MonitorBench is by ASTRAL Group. Its license and the agent dataset license are retained in this repository.
