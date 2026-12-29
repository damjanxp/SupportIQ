# API

Start it with `python -m supportiq serve` (see `README.md`). It listens on this computer
only and has no authentication. Interactive documentation is at `/docs`.

The frozen champion is loaded once at startup. The service never trains or downloads.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Readiness, model version and the status of optional modules |
| `POST /v1/analyze` | Top three products, scores and the review flag for `{"text": "..."}` |
| `GET /v1/metrics` | Final test results for all models, with the split name and dates |

- `needs_review` is true when the best score is below the frozen threshold of 0.65.
- Scores are model outputs, not guarantees. The top three need not sum to one.
- Text is limited to 10,000 characters. Blank, longer or malformed input returns 422.
- If the model cannot be loaded, `/v1/analyze` returns 503 and `/health` says so.
- Every response has an `X-Request-ID` and a `Server-Timing` header.
- Logs contain the request ID, path, status and duration. Complaint text is never logged
  or repeated in an error.
- Entities, similar cases and drafts are reported as `disabled` until they are built.

Checked on 2026-12-29: 200 validation texts gave the same top three labels over HTTP and
offline. Scores differed by less than 0.00005, which is the rounding to four decimals.
Median response time was 8.5 ms.

## Sample requests (PowerShell)

```powershell
Invoke-RestMethod http://localhost:8000/health
```

```powershell
$body = @{ text = 'I sent $300 from my bank account to a contractor who disappeared. The bank says it cannot reverse the payment.' } | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/v1/analyze -Method Post -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 4
```

Response from the frozen champion, with a new `request_id` on each call:

```json
{
  "request_id": "12427827-cd99-4dc1-ac36-e4d943ab6c54",
  "model_version": "M1-20261229T154209Z",
  "top": [
    {
      "label": "Money transfer, virtual currency, or money service",
      "score": 0.6422
    },
    {
      "label": "Checking or savings account",
      "score": 0.2551
    },
    {
      "label": "Credit card",
      "score": 0.0718
    }
  ],
  "needs_review": true,
  "review_threshold": 0.65,
  "entity_status": "disabled",
  "entities": [],
  "retrieval_status": "disabled",
  "similar_cases": [],
  "draft_status": "disabled",
  "draft": null
}
```

```powershell
(Invoke-RestMethod http://localhost:8000/v1/metrics).results.M1.metrics.macro_f1
```
