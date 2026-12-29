import { useRef, useState, type FormEvent } from "react";
import { analyze, ApiError, MAX_CHARACTERS, type Analysis } from "./api";

// Synthetic complaints. The last one is ambiguous on purpose.
const EXAMPLES = [
  {
    name: "Duplicate card charge",
    text: "My credit card statement shows the same $249 charge twice on December 12. The merchant says it only charged me once. Can somebody check?",
  },
  {
    name: "Closed bank account",
    text: "The bank closed my checking account last week and still has not returned my balance of $1,150. Nobody can tell me when I will get it.",
  },
  {
    name: "Unclear: lost payment",
    text: "I sent $300 from my bank account to a contractor who disappeared. The bank says it cannot reverse the payment.",
  },
];

type State =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "done"; analysis: Analysis }
  | { kind: "error"; message: string };

export function Playground() {
  const [text, setText] = useState("");
  const [state, setState] = useState<State>({ kind: "idle" });
  // A ref also blocks a second submit that arrives before the next render.
  const busy = useRef(false);

  const tooLong = text.trim().length > MAX_CHARACTERS;
  const canSubmit = text.trim() !== "" && !tooLong && state.kind !== "loading";

  function change(value: string) {
    setText(value);
    // An old result must not appear to describe the new text.
    setState({ kind: "idle" });
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!canSubmit || busy.current) return;
    busy.current = true;
    setState({ kind: "loading" });
    try {
      setState({ kind: "done", analysis: await analyze(text) });
    } catch (error) {
      const message = error instanceof ApiError ? error.message : "Something went wrong.";
      setState({ kind: "error", message });
    } finally {
      busy.current = false;
    }
  }

  const loading = state.kind === "loading";
  return (
    <section aria-labelledby="analyze-title">
      <h2 id="analyze-title">Analyze a complaint</h2>
      <form onSubmit={submit}>
        <div className="examples">
          <span id="examples-label">Try an example:</span>
          <div role="group" aria-labelledby="examples-label">
            {EXAMPLES.map((example) => (
              <button
                key={example.name}
                type="button"
                className="secondary"
                disabled={loading}
                onClick={() => change(example.text)}
              >
                {example.name}
              </button>
            ))}
          </div>
        </div>
        <label htmlFor="complaint">Complaint text</label>
        <textarea
          id="complaint"
          rows={6}
          value={text}
          readOnly={loading}
          aria-describedby="length"
          aria-invalid={tooLong}
          placeholder="Paste or write a complaint. Leave out names and account numbers."
          onChange={(event) => change(event.target.value)}
        />
        <div className="actions">
          <button type="submit" disabled={!canSubmit}>
            {loading ? "Analyzing…" : "Analyze"}
          </button>
          <span id="length" className={tooLong ? "invalid" : "muted"}>
            {text.trim().length.toLocaleString("en")} of {MAX_CHARACTERS.toLocaleString("en")}{" "}
            characters{tooLong && ": too long, please shorten it"}
          </span>
        </div>
      </form>
      <div aria-live="polite">{state.kind === "done" && <Result analysis={state.analysis} />}</div>
      {state.kind === "error" && (
        <p role="alert" className="notice error">
          <strong>Not analyzed.</strong> {state.message}
        </p>
      )}
    </section>
  );
}

function Result({ analysis }: { analysis: Analysis }) {
  const { top, needs_review, review_threshold } = analysis;
  const best = top[0]?.score ?? 0;
  return (
    <div className="result">
      <h3>Suggested products</h3>
      <ol className="ranking">
        {top.map(({ label, score }) => (
          <li key={label}>
            <span>{label}</span>
            <span className="score">{score.toFixed(2)}</span>
            <span className="track" aria-hidden="true">
              <span className="bar" style={{ width: `${score * 100}%` }} />
            </span>
          </li>
        ))}
      </ol>
      {needs_review ? (
        <p className="notice review">
          <strong>⚠ Needs review.</strong>{" "}
          {review_threshold === null
            ? "Every result needs a person to check it."
            : `The best score, ${best.toFixed(2)}, is below the limit of ${review_threshold.toFixed(2)}. A person should choose the product.`}
        </p>
      ) : (
        <p className="notice clear">
          <strong>✓ No review flag.</strong> The best score is above the limit. It can still be
          wrong, so check it if the text suggests another product.
        </p>
      )}
      <p className="muted">
        Scores come from the model and are not guarantees. Model: {analysis.model_version}
      </p>
    </div>
  );
}
