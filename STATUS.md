# Status

**Last completed phase:** 6, web page (2026-12-29). Phases 0 to 6 are done.

## Results

- Champion: M1, TF-IDF with logistic regression (`M1-20261229T154209Z`).
- Final test, run once: macro F1 0.7655, accuracy 85.2%. MiniLM with XGBoost: 0.7555.
- Review threshold 0.65: on the test set 85.9% accepted with 90.5% accuracy.
- API and offline predictions agree within rounding on 200 validation texts.
- 86 Python tests and 12 web tests pass on Windows 11.
- Checked in a browser: an ambiguous complaint with the review flag, a stopped service,
  a phone-sized screen, and light and dark colors.

## Decisions

- The tested model is frozen in `reports/frozen.json`. The API loads exactly that file.
- MiniLM and the numeric features are not served: they are slower and not more accurate.
- The API listens on this computer only and never logs complaint text.
- `POST /v1/feedback` is optional in the brief and is not built. The page shows
  alternatives but cannot store a corrected product yet.

## Blockers

None.

## Next step: Phase 7 (brief pages 13 and 14)

Fresh-environment test, model card, lint and continuous integration, sample requests and
a demo script. Phase 8 is optional: feedback, named entities, similar cases.
