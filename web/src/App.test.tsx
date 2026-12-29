import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

const ANALYSIS = {
  request_id: "r1",
  model_version: "M1-test",
  top: [
    { label: "Credit card", score: 0.91 },
    { label: "Debt collection", score: 0.05 },
    { label: "Mortgage", score: 0.02 },
  ],
  needs_review: false,
  review_threshold: 0.65,
};

const metrics = (macro: number) => ({
  rows: 4,
  macro_f1: macro,
  accuracy: 0.75,
  top_3_accuracy: 1,
  per_label: {
    "Credit card": { precision: 1, recall: 0.5, f1: 0.67, support: 2 },
    "Debt collection": { precision: 0.67, recall: 1, f1: 0.8, support: 2 },
  },
  confusion_matrix: [
    [1, 1],
    [0, 2],
  ],
});

const REPORT = {
  available: true,
  split: "test",
  first_date: "2025-11-01",
  last_date: "2025-12-31",
  champion: "M1",
  results: {
    M0: { run_id: "M0-x", metrics: metrics(0.111) },
    M1: { run_id: "M1-x", metrics: metrics(0.777) },
  },
};

const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status }));

let analyzeReply: () => Promise<Response>;
let reportReply: () => Promise<Response>;
const fetchMock = vi.fn((path: string, _init?: RequestInit) =>
  path === "/v1/analyze" ? analyzeReply() : reportReply(),
);
const analyzeCalls = () => fetchMock.mock.calls.filter(([path]) => path === "/v1/analyze");

beforeEach(() => {
  analyzeReply = () => json(ANALYSIS);
  reportReply = () => json(REPORT);
  fetchMock.mockClear();
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(cleanup);

const submitButton = () => screen.getByRole<HTMLButtonElement>("button", { name: /^Analyz/ });
const textBox = () => screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Complaint text" });

describe("playground", () => {
  it("works with the keyboard alone and shows labels with numbers", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.tab();
    expect(document.activeElement?.textContent).toBe("Duplicate card charge");
    await user.keyboard("{Enter}");
    expect(textBox().value).toContain("$249");
    await user.tab();
    await user.tab();
    await user.tab();
    expect(document.activeElement).toBe(textBox());
    await user.tab();
    await user.keyboard("{Enter}");

    const items = within(await screen.findByRole("list")).getAllByRole("listitem");
    expect(items.map((item) => item.textContent)).toEqual([
      "Credit card0.91",
      "Debt collection0.05",
      "Mortgage0.02",
    ]);
    expect(screen.getByText(/No review flag/)).toBeTruthy();
    const body = JSON.parse(String(analyzeCalls()[0]?.[1]?.body));
    expect(body).toEqual({ text: textBox().value });
  });

  it("explains in words why a result needs review", async () => {
    const top = [{ label: "Credit card", score: 0.41 }];
    analyzeReply = () => json({ ...ANALYSIS, top, needs_review: true });
    const user = userEvent.setup();
    render(<App />);
    await user.type(textBox(), "unclear");
    await user.click(submitButton());
    expect(await screen.findByText(/Needs review/)).toBeTruthy();
    expect(screen.getByText(/0\.41, is below the limit of 0\.65/)).toBeTruthy();
  });

  it("sends one request when submitted twice", async () => {
    let finish = (_: Response) => {};
    analyzeReply = () => new Promise((resolve) => (finish = resolve));
    const user = userEvent.setup();
    render(<App />);
    await user.type(textBox(), "text");
    await user.dblClick(submitButton());
    expect(submitButton().textContent).toBe("Analyzing…");
    expect(submitButton().disabled).toBe(true);
    expect(analyzeCalls()).toHaveLength(1);
    finish(await json(ANALYSIS));
    await screen.findByText("Suggested products");
  });

  it("does not submit blank or too long text", async () => {
    const user = userEvent.setup();
    render(<App />);
    expect(submitButton().disabled).toBe(true);
    await user.type(textBox(), "   ");
    expect(submitButton().disabled).toBe(true);
    await user.clear(textBox());
    await user.click(textBox());
    await user.paste("a".repeat(10_001));
    expect(submitButton().disabled).toBe(true);
    expect(screen.getByText(/too long, please shorten it/)).toBeTruthy();
  });

  it.each([
    ["an unavailable model", () => json({}, 503), /model is unavailable/],
    ["a network failure", () => Promise.reject(new TypeError("x")), /cannot be reached/],
    ["rejected text", () => json({}, 422), /was not accepted/],
    ["a server error", () => json({}, 500), /went wrong in the service/],
  ])("keeps the text and allows a retry after %s", async (_name, reply, message) => {
    analyzeReply = reply;
    const user = userEvent.setup();
    render(<App />);
    await user.type(textBox(), "my text");
    await user.click(submitButton());
    expect((await screen.findByRole("alert")).textContent).toMatch(message);
    expect(textBox().value).toBe("my text");
    analyzeReply = () => json(ANALYSIS);
    await user.click(submitButton());
    expect(await screen.findByText("Suggested products")).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("clears an old result when the text changes", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.type(textBox(), "text");
    await user.click(submitButton());
    await screen.findByText("Suggested products");
    await user.type(textBox(), "!");
    expect(screen.queryByText("Suggested products")).toBeNull();
  });
});

describe("comparison", () => {
  it("shows measured values with the split and lets the user pick a model", async () => {
    const user = userEvent.setup();
    render(<App />);
    const table = await screen.findByRole("table", { name: "Results by model" });
    expect(within(table).getByText("0.7770")).toBeTruthy();
    expect(within(table).getByText("In use").closest("tr")?.textContent).toContain("M1");
    expect(screen.getByText(/test set, received from 2025-11-01 to 2025-12-31/)).toBeTruthy();
    const picker = screen.getByRole<HTMLSelectElement>("combobox");
    expect(picker.value).toBe("M1");
    await user.selectOptions(picker, "M0");
    expect(picker.value).toBe("M0");
  });

  it("has an empty state", async () => {
    reportReply = () => json({ ...REPORT, available: false, results: {} });
    render(<App />);
    expect(await screen.findByText(/No final evaluation/)).toBeTruthy();
  });

  it("can be retried after a failure", async () => {
    reportReply = () => Promise.reject(new TypeError("x"));
    const user = userEvent.setup();
    render(<App />);
    const retry = await screen.findByRole("button", { name: "Try again" });
    reportReply = () => json(REPORT);
    await user.click(retry);
    await waitFor(() => screen.getByRole("table", { name: "Results by model" }));
  });
});
