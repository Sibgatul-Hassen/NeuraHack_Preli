# ScamShield BD | Take It Safely

## Reproduce this submission

Use a Python 3.13 kernel with NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, threadpoolctl 3.8.0, RapidFuzz 3.14.6, tokenizers 0.22.1 and ONNX Runtime 1.23.2. Install the pinned packages in the kernel environment with the following command.

```sh
python -m pip install numpy==2.5.5 scipy==1.18.1 scikit-learn==1.9.1 threadpoolctl==3.8.0 rapidfuzz==3.14.6 tokenizers==0.22.1 onnxruntime==1.23.2
```

1. Provide the official preliminary data ZIP or the extracted `sample.csv`, `test.csv` and `sample_submission.csv`. Set `SCAMSHIELD_DATA` to the ZIP or directory as needed.
2. The notebook downloads the public tokenizer and E5 weights from the Hugging Face model's `main` branch without a key. For an offline run, point `NEURAHACK_E5` at a directory containing `tokenizer.json` and `onnx/model_quantized.onnx` from that branch.
3. Run the cells in order. `SCAMSHIELD_OUTPUT` optionally sets the output directory. This package selects the contextual candidate for `submission.csv`; the locally highest-ranked candidate is written to `submission_alternate.csv`. Both use the same frozen training artifacts.
4. The two outputs correspond to the candidates below for the original 500,000-row competition set. Each candidate is checked against the template header, unique ID set and test order. Validation also checks integer labels and actions, finite confidence, and sorted, distinct technique codes.

| Output | Candidate |
|---|---|
| submission.csv | Contextual fallback |
| submission_alternate.csv | Word repair and scope |

The reference run used a local Intel Core i3-10110U CPU with four logical processors and 8 GB installed memory. Numerical and ONNX inference used one thread. A systematic 2,000-row preflight drawn from across the file took 20.334 seconds. The full notebook took 3,964.9 seconds. Producing and checking both prediction files took 3,825.1 seconds, including 3,811.0 seconds in the prediction loop. The P95 time per record, amortized over batches, was 8.83 ms. An independent refit reproduced 2,000 systematically sampled rows per candidate byte-for-byte. Separate three-case checks on a mid-thread credential request, an end-of-thread gift fee and a payment link passed for both candidates. The package uses an empty `.env`. All inference is local and the API cost is zero.

## Method and data

The labeled data comprise 86 official conversations. Character and word TF-IDF classifiers, a fold-specific spelling dictionary and turn-aware rules model requests, warnings, and completed transactions. An explicit limited-scope negation check handles waived fees, quoted warnings and issued codes. The priority rules distinguish credential requests, deceptive gifts involving parcel fees, and genuine promotions. A coercive payment requires corroborating evidence such as an unfamiliar destination and urgency. Explicit requests for credentials or payment have precedence over contacting the sender or visiting a link. Benign classes emit `NONE` and action 0.

The notebook reproduces 48 earlier trilingual scenario families in two message formats, yielding 288 examples, plus four noise-only examples. It also contains 19 new trilingual families in two formats, yielding 114 additional forms, and an action-description list. Individual heads use the subsets shown in the code. All 60 authored scenario checks and the explicitly disclosed regression samples are held out from fitting. Only training-fold documents and authored supervision contribute to word correction, supervised similarity, semantic projection and calibration. Test records are used only for frozen predictions, timing and ID checks.

The semantic candidates use frozen multilingual E5-small. The encoder supplies contextual subword and sentence vectors on training records. The contextual candidate also applies the frozen encoder to ambiguous individual messages. A training-only classifier determines how those vectors contribute to labels, actions and techniques. Long inputs retain the beginning and end at the 192-token teacher window and the 384-token lookup window.

## Validation and limitations

The 86 originals form 70 template groups. Five outer folds evaluate predictions. Inside each training partition, three inner folds select technique thresholds and calibrate label correctness. Seed 2026 and the explicit offsets in code reproduce the splits and perturbations, including 421 for training-time spacing, 57011 for local validation noise, and 8801 for the distinct channel-corruption test. The brand holdout contains 12 examples. The low-similarity slice comprises the third of outer validation records least similar to their corresponding training fold.

| Metric | Local primary | Submitted contextual candidate |
|---|---:|---:|
| Grouped Task A macro F1 | 0.9741 | 0.9489 |
| Grouped technique macro F1 | 0.9046 | 0.8766 |
| Grouped action macro F1 | 0.8976 | 0.8398 |
| Grouped 1 − Brier | 0.9772 | 0.9578 |
| Local corruption Task A | 0.9480 | 0.9061 |
| Separate corruption Task A | 0.9403 | 0.8540 |
| Brand holdout Task A | 1.0000 | 1.0000 |
| Low-similarity Task A | 0.9293 | 0.7883 |
| Authored scenarios Task A | 0.5395 | 0.8160 |
| Authored scenarios action macro F1 | 0.4706 | 0.7378 |

The local primary ranked highest on the weighted local selection criteria. This package deliberately designates `Contextual fallback`, the highest-ranked contextual candidate meeting the predetermined 0.01 clean Task A tolerance, as `submission.csv`. The local primary remains the secondary generated candidate. Both passed 15 original and 13 reviewer-driven prediction checks. Known review failures informed development of the scoped rules. The 60 authored narratives, the 12-row brand holdout and the low-similarity slice each capture a different aspect of generalization. Private subset membership and true competition scores are unknown.

## Resource declaration

- NSUCEC supplied the organizer data, problem statement, class/technique/action definitions, rules and metric. The Data tab lists CC BY-NC-SA 4.0 and the competition rules govern data use. [Competition Data](https://www.kaggle.com/competitions/nsucec-neurahack-2026-preliminary/data) and [Overview](https://www.kaggle.com/competitions/nsucec-neurahack-2026-preliminary/overview)
- The public multilingual E5-small model from intfloat is MIT-licensed. We use Xenova's quantized ONNX conversion from its `main` branch. The notebook includes the public asset URLs. [Original model card](https://huggingface.co/intfloat/multilingual-e5-small) and [conversion repository](https://huggingface.co/Xenova/multilingual-e5-small)
- Python uses the PSF license. NumPy, SciPy, scikit-learn and threadpoolctl use BSD licenses. RapidFuzz and ONNX Runtime use MIT. Hugging Face tokenizers uses Apache-2.0. [Numerical libraries](https://scikit-learn.org/), [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz), [ONNX Runtime](https://github.com/microsoft/onnxruntime) and [tokenizers](https://github.com/huggingface/tokenizers)
- OpenAI Codex assisted with implementation, authored training scenarios, diagnostics and analysis. Anthropic Claude supplied team-local review and regression feedback. The team's mock-round work informed the pinned E5 loader and lexical baseline. No additional labeled corpus, hosted inference service or API key is used.
