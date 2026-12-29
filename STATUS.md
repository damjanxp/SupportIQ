# Status

**Last completed phase:** 7, delivery (2026-12-29). Phases 0 to 7 are done, except for the
two open items below.

## Results

- Champion: M1, TF-IDF with logistic regression (`M1-20261229T154209Z`).
- Final test, run once: macro F1 0.7655, accuracy 85.2%. MiniLM with XGBoost: 0.7555.
- Review threshold 0.65: on the test set 85.9% accepted with 90.5% accuracy.
- API and offline predictions agree within rounding on 200 validation texts.
- 86 Python tests and 12 web tests pass on Windows 11.
- A fresh clone, installed by following `README.md`, passes lint, the web tests and build,
  and all Python tests. The two known-error tests are skipped there, because the trained
  model is not in the repository.
- Checked in a browser: an ambiguous complaint with the review flag, a stopped service,
  a phone-sized screen, and light and dark colors.

## Decisions

- The tested model is frozen in `reports/frozen.json`. The API loads exactly that file.
- MiniLM and the numeric features are not served: they are slower and not more accurate.
- The API listens on this computer only and never logs complaint text.
- CI runs Python on Windows, because `requirements.lock` was recorded there.
- `POST /v1/feedback` is optional in the brief and is not built. The page shows
  alternatives but cannot store a corrected product yet.

## Open

- The first CI run (2026-12-29) passed the web job and failed one Python test: a new machine
  prints a Matplotlib font cache notice, and the test expected no messages. The test is
  fixed and the failure was reproduced locally. CI has to confirm it after the next push.
- The walkthrough video has to be recorded by the user. Script: `docs/walkthrough.md`.

## Next step

Test the demo with the user: `.\.venv\Scripts\python.exe -m supportiq serve`. Phase 8 is
optional: feedback, named entities, similar cases, fine-tuning.
