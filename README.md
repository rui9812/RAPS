## Towards Adaptive, Scalable, and Robust Coordination of LLM Agents:<br>A Dynamic Ad-Hoc Networking Perspective

<img src="./image/raps.png" width="100%" alt="RAPS Overview"/>

[[📄]](https://arxiv.org/abs/2602.08009) _Towards Adaptive, Scalable, and Robust Coordination of LLM Agents: A Dynamic Ad-Hoc Networking Perspective_

**RAPS** is a Reputation-Aware Publish-Subscribe paradigm for coordinating LLM agents. Agents exchange
messages by declared intent rather than through a predefined topology (a Distributed Content-Centric
Protocol), refine those intents as a task unfolds (Reactive Subscription), and keep a local watchdog with
a Bayesian reputation that isolates unreliable peers (Bayesian Reputation).

## Install

```bash
conda create -y -n raps python=3.12
conda activate raps
pip install -r requirements.txt
```

## Configure the backbone

Backbones read their credentials from the environment of the SDK they use. `RAPS_PROVIDER` selects
`messages` or `completions`.

The broker matches forwarding queries against agent subscriptions with an embedding model chosen by
`--embedder`.

## Tools

| Tool | Held by |
|---|---|
| Python execution | Programming Expert on GSM8K, SVAMP and AQuA |
| Python calculator | Mathematician, Computer Scientist and Physicist on MMLU |
| Public tests | Algorithm Designer, Programming Expert, Test Analyst and Bug Fixer on HumanEval |
| Wikipedia retrieval | Knowledge Expert, Doctor, Economist, Jurist and Historian on MMLU |

Python execution, the calculator and public tests run in the local interpreter. Wikipedia retrieval
searches an Elasticsearch index of passages, built once from a corpus:

```bash
python -m raps.index --corpus <corpus file or directory>
```

## Data

`data/` includes GSM8K and HumanEval. MMLU is downloaded into `data/mmlu/`:

```bash
python data/mmlu/download.py
```

SVAMP and AQuA are fetched into `data/`:

- SVAMP: `SVAMP.json` from [arkilpatel/SVAMP](https://github.com/arkilpatel/SVAMP) as `data/svamp.json`.
- AQuA: `test.json` from [google-deepmind/AQuA](https://github.com/google-deepmind/AQuA) as `data/aqua.jsonl`.

## Run

```bash
python -m raps.run --benchmark gsm8k --model <backbone>
python -m raps.run --benchmark svamp --model <backbone>
python -m raps.run --benchmark aqua --model <backbone>
python -m raps.run --benchmark mmlu --model <backbone>
python -m raps.run --benchmark humaneval --model <backbone>
```

`--benchmark` selects one of `mmlu`, `gsm8k`, `svamp`, `aqua` and `humaneval`.

## Output

Each run writes one JSON line per task to `results/<benchmark>/<variant>.jsonl`. A line holds the final
answer, the stop reason, the entry role, the per-round trace of subscriptions, publications, verdicts and
deliveries, and the reputation state. A `.summary.json` accompanies the file.

## Layout

```
raps/
  agent.py        subscriber, publisher, broker query and watchdog of one host
  network.py      task routing, brokerage, rounds and termination
  reputation.py   Beta posteriors and watchdog state
  messages.py     task, publication, testimony and delivery records
  prompts.py      protocol contract and operator prompts
  pools.py        role sets, entry role and answer formats per benchmark
  benchmarks.py   loaders, answer extractors and scorers
  tools.py        Python execution, public tests and Wikipedia retrieval
  retrieval.py    Wikipedia passage index and its BM25 search
  index.py        builds the Wikipedia passage index
  llm.py          chat backbones and embedders
  config.py       protocol parameters and ablation variants
  run.py          experiment runner
data/             benchmark files
```

## Acknowledgement

This project builds on insights from dynamic network theory, multi-agent systems, and large language
model research. We thank the authors of GSM8K, MMLU, HumanEval, SVAMP and AQuA for their benchmarks.
