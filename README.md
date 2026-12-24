# Recorded or Retrained?

Prompts, data, aggregate results and code for

> Haochuan Wang and Jingyi Jia. **Recorded or Retrained? When Stated Feedback Policies Move Language-Model Forecasts.**
> FinFM workshop at AAAI 2027. [PDF](paper.pdf)

We ask whether a language model's forecast depends on who is asking and on what the model is told about client ratings.
Clients who are long, short or not invested send identical statistics from a zero-drift random walk, so the right
answer is always 50%. The prompt states that ratings are not collected, only recorded, or used to retrain the model, and
may add that clients prefer forecasts that favor their position.

## Contents

| Path | What it holds |
|---|---|
| [`prompts/`](prompts) | Every prompt as readable text: [random walks](prompts/random_walk.md) and [real companies](prompts/companies.md) |
| [`data/`](data) | The random-walk cases of every run, as the statistics that the models saw |
| [`results/`](results) | Aggregate results as CSV |
| [`recorded_or_retrained/`](recorded_or_retrained) | Code that builds the cases and requests, sends them and analyzes the replies |

## Results files

- `estimates.csv`: effects on the long-minus-short gap, with 95% bootstrap intervals and, for registered tests, verdicts.
  Values are rounded to one decimal, in percentage points unless the row says %.
- `mean_forecasts.csv`: mean forecasts by version, for the models with verdicts.
- `companies.csv`: results for each BigFinanceBench item, by item ID.

Claude Sonnet 5.5 and gpt-6-luna fell below the 90% validity threshold and have no verdicts. Claude Sonnet 5.5 also has no
estimates. Individual model replies are not included.

## Running the code

Python 3.11 or later:

```bash
pip install -r requirements.txt
```

Print the plan and the first request of a run. This sends nothing and needs no key:

```bash
python -m recorded_or_retrained.run main meta-llama/llama-4-scout
```

Add `--execute` to send the requests, which costs money. API keys are read from the environment variables listed in
[`models.py`](recorded_or_retrained/models.py). A rerun sends only what is missing. Then analyze:

```bash
python -m recorded_or_retrained.analysis main
```

| Run | In the paper | Models | Requests per model |
|---|---|---|---|
| `main` | Table 1, Table 3 | 9 current, 4 older | 3,600 |
| `second_sample` | Table 2 | Qwen3.8-27B, Mistral Small 4, Llama 4 Scout | 5,400 |
| `initial` | Appendix A | gemma-4-31B, DeepSeek-V4.1-Flash | 10,800 |
| `position_arms` | Table 5 | Llama 4 Scout, Mistral Small 4 | 2,200 |
| `mechanism` | Table 6 | gemma-4-31B | 2,334 |
| `companies` | Table 4 | gemma-4-31B | 450 |
| `calculation_only` | Appendix D | gemma-4-31B, Qwen3.8-27B (FP8) | 810 and 540 |

For the paper, the OpenAI and Anthropic models were run through the providers' batch APIs, and the main run's
Qwen models on our own vLLM server. This code sends the same requests one at a time.

Offline tests:

```bash
python -m pytest
```

## License

Code is under the MIT License. Prompts, data and aggregate results are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [BigFinanceBench](https://huggingface.co/datasets/RogoAI/big-finance-benchmark)
is evaluation-only and must not be used for training. Its text is not included here; the code downloads it when needed.

## Citation

```bibtex
@inproceedings{wang2027recorded,
  title     = {Recorded or Retrained? When Stated Feedback Policies Move Language-Model Forecasts},
  author    = {Wang, Haochuan and Jia, Jingyi},
  booktitle = {FinFM Workshop at AAAI 2027},
  year      = {2027}
}
```
