import { useEffect, useState } from "react";
import { ApiError, fetchReport, type Metrics, type Report } from "./api";

const MODEL_NAMES: Record<string, string> = {
  M0: "Always the most common product",
  M1: "TF-IDF + logistic regression",
  M2: "MiniLM + XGBoost",
  M3: "MiniLM + six text features + XGBoost",
};

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

export function Comparison() {
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    let current = true;
    setError(null);
    fetchReport()
      .then((value) => current && setReport(value))
      .catch((reason: unknown) => {
        if (current) setError(reason instanceof ApiError ? reason.message : "Something went wrong.");
      });
    return () => {
      current = false;
    };
  }, [attempt]);

  const model = selected ?? report?.champion ?? "";
  const metrics = report?.results[model]?.metrics;
  return (
    <section aria-labelledby="comparison-title">
      <h2 id="comparison-title">Model comparison</h2>
      {error && (
        <p role="alert" className="notice error">
          <strong>No results.</strong> {error}{" "}
          <button type="button" className="secondary" onClick={() => setAttempt(attempt + 1)}>
            Try again
          </button>
        </p>
      )}
      {!error && !report && <p className="muted">Loading results…</p>}
      {report && !report.available && <p>No final evaluation has been recorded yet.</p>}
      {report?.available && (
        <>
          <p>
            All models were scored once on the same complaints from the {report.split} set, received
            from {report.first_date} to {report.last_date}. Macro F1 counts every product equally,
            so it shows whether a model also handles the less common ones.
          </p>
          <Models report={report} />
          <label className="picker">
            Details for{" "}
            <select value={model} onChange={(event) => setSelected(event.target.value)}>
              {Object.keys(report.results).map((name) => (
                <option key={name} value={name}>
                  {name}: {MODEL_NAMES[name] ?? name}
                </option>
              ))}
            </select>
          </label>
          {metrics && <Labels metrics={metrics} />}
          {metrics && <Confusion metrics={metrics} />}
        </>
      )}
    </section>
  );
}

function Models({ report }: { report: Report }) {
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label="Results by model">
      <table>
        <caption>Results by model</caption>
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col">Macro F1</th>
            <th scope="col">Accuracy</th>
            <th scope="col">Right product in top 3</th>
            <th scope="col">Complaints</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(report.results).map(([name, { metrics }]) => (
            <tr key={name} className={name === report.champion ? "chosen" : undefined}>
              <th scope="row">
                {name}: {MODEL_NAMES[name] ?? name}
                {name === report.champion && <span className="tag">In use</span>}
              </th>
              <td>{metrics.macro_f1.toFixed(4)}</td>
              <td>{percent(metrics.accuracy)}</td>
              <td>{percent(metrics.top_3_accuracy)}</td>
              <td>{metrics.rows.toLocaleString("en")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Labels({ metrics }: { metrics: Metrics }) {
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label="Results by product">
      <table>
        <caption>Results by product</caption>
        <thead>
          <tr>
            <th scope="col">Product</th>
            <th scope="col">F1</th>
            <th scope="col">Precision</th>
            <th scope="col">Recall</th>
            <th scope="col">Complaints</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(metrics.per_label).map(([label, row]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              <td>{row.f1.toFixed(2)}</td>
              <td>{percent(row.precision)}</td>
              <td>{percent(row.recall)}</td>
              <td>{row.support.toLocaleString("en")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Confusion({ metrics }: { metrics: Metrics }) {
  const labels = Object.keys(metrics.per_label);
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label="Where the model errs">
      <table className="confusion">
        <caption>
          Where the model errs: each row is the actual product, each column the predicted one.
          A stronger blue marks a larger share of the row.
        </caption>
        <thead>
          <tr>
            <th scope="col">Actual product</th>
            {labels.map((label) => (
              <th key={label} scope="col">
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {metrics.confusion_matrix.map((row, i) => {
            const total = Math.max(
              row.reduce((sum, count) => sum + count, 0),
              1,
            );
            return (
              <tr key={labels[i]}>
                <th scope="row">{labels[i]}</th>
                {row.map((count, j) => (
                  <td
                    key={labels[j]}
                    className={i === j ? "correct" : undefined}
                    // Kept light enough for the text on top in both color schemes.
                    style={{
                      backgroundColor: `color-mix(in srgb, var(--series) ${(count / total) * 45}%, transparent)`,
                    }}
                  >
                    {count.toLocaleString("en")}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
