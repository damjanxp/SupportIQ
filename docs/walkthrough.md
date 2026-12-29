# Two-minute walkthrough

Script for a recorded demo. Use only the synthetic examples on the page. Start the service
as described in `README.md` and open http://localhost:8000.

| Time | Show | Say |
|---|---|---|
| 0:00 | **Duplicate card charge**, Analyze | "SupportIQ suggests which team should handle a complaint. Here it suggests Credit card with a score of 1.00." |
| 0:20 | **Unclear: lost payment**, Analyze | "This one could be a money transfer or a bank account problem. The best score is 0.64, below the limit of 0.65, so a person decides." |
| 0:45 | Text above the comparison table | "I trained on January to August 2025 and tested once on November and December. A random split would let the model see the future." |
| 1:05 | Results by model | "TF-IDF with logistic regression reached a macro F1 of 0.766, against 0.756 for MiniLM with XGBoost. The gap is small, but the simpler model is about 60 times faster." |
| 1:25 | Paste: "This is not about my credit card. My checking account was closed without notice." | "A real error: it counts words and does not understand 'not', so it confidently says Credit card." |
| 1:45 | Money transfer row in the product table | "Money transfer is the weakest class, with an F1 of 0.63. Next I would test a fine-tuned encoder on a new, untouched period." |

To show a backend failure, stop the service and press Analyze again. The page keeps the
text and explains that the service cannot be reached.
