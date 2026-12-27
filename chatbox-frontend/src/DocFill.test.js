import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { TextDecoder, TextEncoder } from "util";
import DocFill, { highlight } from "./DocFill";

Object.assign(global, { TextDecoder });

const sample = { id: "rental", title: "Check a rental contract", description: "", template: "list.docx", files: ["contract.pdf"] };
const slot = (id, label, row, column) => ({ id, label, column: `t0:${label}`, group: `t0r${row}`, group_label: "Rent", ref: `t:0:${row}:${column}` });
const cite = (document, quote, text) => ({ source_id: "D1-1", document, kind: "file", location: "Page 1", quote, text, url: null, official: false, retrieved_on: null });
const base = { kind: "fact", value: "", suggestion: "", note: "", problem: "", calculation: "", citations: [], alternatives: [] };
const events = [
  { type: "template", name: "list.docx", slots: [slot("S1", "Contract", 1, 1), slot("S2", "Listing", 1, 2), slot("S3", "Deposit", 1, 3)] },
  { type: "step", group: "Rent", icon: "file", text: "Searching your files" },
  { type: "answers", answers: [
    { ...base, slot_id: "S1", status: "verified", value: "SEK 14,500", citations: [cite("contract.pdf", "SEK 14,500", "The rent is SEK 14,500 per month.")] },
    { ...base, slot_id: "S2", status: "conflict", alternatives: [
      { value: "14500", citations: [cite("contract.pdf", "14,500", "SEK 14,500")] },
      { value: "13900", citations: [cite("listing.docx", "13,900", "SEK 13,900")] }] },
    { ...base, slot_id: "S3", status: "unverified", suggestion: "One month", problem: "There is no evidence." }] },
  { type: "done" },
];

function mockServer(lines = events) {
  const bytes = new TextEncoder().encode(lines.map(e => JSON.stringify(e)).join("\n") + "\n");
  global.fetch = jest.fn(async url => {
    if (url.endsWith("/samples")) return { ok: true, json: async () => [sample] };
    if (url.endsWith("/export")) return { ok: true, blob: async () => new Blob(["x"]) };
    // Split mid-line to prove partial chunks are reassembled.
    const chunks = [bytes.slice(0, 50), bytes.slice(50)];
    return { ok: true, body: { getReader: () => ({ read: async () => (chunks.length ? { done: false, value: chunks.shift() } : { done: true }) }) } };
  });
}

async function runExample() {
  render(<DocFill />);
  fireEvent.click(await screen.findByRole("button", { name: "Try this example" }));
  await screen.findByText("2 blanks need your attention");
}

test("an answer opens its source with the quoted words highlighted", async () => {
  mockServer();
  await runExample();
  fireEvent.click(screen.getByRole("button", { name: /SEK 14,500 Verified/ }));
  const evidence = screen.getByRole("complementary", { name: "Evidence" });
  expect(within(evidence).getByText("SEK 14,500", { selector: "mark" })).toBeInTheDocument();
  expect(within(evidence).getByText(/contract\.pdf/)).toBeInTheDocument();
});

test("the user settles conflicts, unverified text stays out, and export needs a review", async () => {
  mockServer();
  URL.createObjectURL = jest.fn(() => "blob:x");
  URL.revokeObjectURL = jest.fn();
  jest.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  await runExample();
  const download = screen.getByRole("button", { name: "Download Word file" });
  expect(download).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "Sources disagree" }));
  fireEvent.click(screen.getByRole("button", { name: "Use 13900" }));
  expect(screen.getByText("1 blank needs your attention")).toBeInTheDocument();
  fireEvent.click(screen.getByLabelText("I have reviewed the answers"));
  fireEvent.click(download);
  await waitFor(() => expect(URL.revokeObjectURL).toHaveBeenCalled());
  const [, options] = global.fetch.mock.calls.find(([url]) => url.endsWith("/export"));
  expect(JSON.parse(options.body.get("answers"))).toEqual({ S1: "SEK 14,500", S2: "13900", S3: "" });
});

test("a PDF form is downloaded as a PDF, and its open blanks stay empty", async () => {
  const [answered, , open] = events[2].answers;
  mockServer([{ ...events[0], name: "form.pdf" },
    { type: "answers", answers: [answered, { ...open, slot_id: "S2" }, { ...open, slot_id: "S3", status: "missing" }] }, { type: "done" }]);
  URL.createObjectURL = jest.fn(() => "blob:x");
  URL.revokeObjectURL = jest.fn();
  jest.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  await runExample();
  fireEvent.click(screen.getByLabelText("I have reviewed the answers"));
  fireEvent.click(screen.getByRole("button", { name: "Download PDF file" }));
  await waitFor(() => expect(URL.revokeObjectURL).toHaveBeenCalled());
  const [, options] = global.fetch.mock.calls.find(([url]) => url.endsWith("/export"));
  expect(JSON.parse(options.body.get("answers"))).toEqual({ S1: "SEK 14,500", S2: "", S3: "" });
});

test("a blank that follows from a disputed one is filled in by the same choice", async () => {
  const [contract, listing] = events[2].answers[1].alternatives.map(option => option.citations);
  mockServer([events[0], { type: "answers", answers: [
    events[2].answers[0], events[2].answers[1],
    { ...base, slot_id: "S3", kind: "computed", status: "conflict", depends_on: "S2", alternatives: [
      { value: "43500", calculation: "14500 * 3 = 43500.00", status: "verified", citations: contract },
      { value: "41700", calculation: "13900 * 3 = 41700.00", status: "verified", citations: listing }] }] }, { type: "done" }]);
  render(<DocFill />);
  fireEvent.click(await screen.findByRole("button", { name: "Try this example" }));
  await screen.findByText("1 blank needs your attention"); // one choice, not two
  fireEvent.click(screen.getByRole("button", { name: "Follows your choice" }));
  fireEvent.click(screen.getByRole("button", { name: "Go to Listing" }));
  fireEvent.click(screen.getByRole("button", { name: "Use 13900" }));
  expect(screen.getByText("Every blank has an answer")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "41700 Verified" }));
  expect(screen.getByText("Calculation: 13900 * 3 = 41700.00")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: /^13900/ }));
  fireEvent.click(screen.getByRole("button", { name: "Use 14500" }));
  expect(screen.getByRole("button", { name: "43500 Verified" })).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("Your answer"), { target: { value: "15000" } });
  fireEvent.click(screen.getByRole("button", { name: "Save answer" }));
  expect(screen.getByText("1 blank needs your attention")).toBeInTheDocument(); // an old result must not stay
  expect(screen.queryByText("43500")).toBeNull();
});

test("the page shows which law was used and why, or that none could be confirmed", async () => {
  const law = { name: "Privatuthyrningslag (2026:772) | Sveriges riksdag", url: "https://riksdagen.se/x", sections: [],
    reason: "The landlord is a private person.", citations: [cite("contract.pdf", "private individual", "A private individual.")] };
  mockServer([events[0], { type: "law", laws: [law], problem: "" }, ...events.slice(1)]);
  await runExample();
  const box = screen.getByRole("region", { name: "Law used" });
  expect(within(box).getByRole("link", { name: "Privatuthyrningslag (2026:772)" })).toHaveAttribute("href", law.url);
  expect(within(box).getByText(law.reason)).toBeInTheDocument();
  expect(within(box).getByText("private individual", { selector: "mark" })).toBeInTheDocument();
  mockServer([events[0], { type: "law", laws: [], problem: "No law was found in time." }, ...events.slice(1)]);
  fireEvent.click(screen.getByRole("button", { name: "Start over" }));
  fireEvent.click(await screen.findByRole("button", { name: "Try this example" }));
  expect(await screen.findByText(/not proven which law applies/)).toBeInTheDocument();
});

test("example files open in a preview, and close again", async () => {
  mockServer();
  const server = global.fetch;
  global.fetch = jest.fn(async url => url.endsWith("/list.docx/preview")
    ? { ok: true, json: async () => [{ text: "Checklist" }, { rows: [["Rent", ""]] }] } : server(url));
  render(<DocFill />);
  fireEvent.click(await screen.findByRole("button", { name: "list.docx" }));
  const dialog = screen.getByRole("dialog", { name: "Preview of list.docx" });
  expect(await within(dialog).findByText("Checklist")).toBeInTheDocument();
  expect(within(dialog).getAllByRole("cell")).toHaveLength(2);
  expect(within(dialog).getByRole("link", { name: "Download" })).toHaveAttribute("href", expect.stringMatching(/list\.docx$/));
  fireEvent.click(within(dialog).getByRole("button", { name: "Close" }));
  expect(screen.queryByRole("dialog")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "contract.pdf" }));
  expect(screen.getByTitle("contract.pdf")).toHaveAttribute("src", expect.stringMatching(/contract\.pdf\?inline=true$/));
});

test("an answer from a photo shows the line on the photo", async () => {
  const photo = { ...cite("receipt.jpg", "48,50", "SUMME EUR 48,50"), document_id: "D1", box: [100, 800, 900, 850, 900, 900, 100, 850, 1200, 1600] };
  mockServer([events[0], { type: "answers", answers: [
    { ...base, slot_id: "S1", status: "verified", value: "48.50", citations: [photo] }] }, { type: "done" }]);
  const server = global.fetch;
  global.fetch = jest.fn(async url => url.endsWith("/samples")
    ? { ok: true, json: async () => [{ ...sample, files: ["receipt.jpg"] }] } : server(url));
  await runExample();
  fireEvent.click(screen.getByRole("button", { name: /48.50 Verified/ }));
  const link = screen.getByRole("link", { name: "Open receipt.jpg" });
  expect(link).toHaveAttribute("href", expect.stringMatching(/rental\/receipt\.jpg\?inline=true$/));
  expect(link.querySelector("polygon")).toHaveAttribute("points", "100 800 900 850 900 900 100 850");
  expect(screen.getByText(/Compare it with the picture/)).toBeInTheDocument();
  fireEvent.error(link.querySelector("img"));
  expect(screen.queryByRole("link", { name: "Open receipt.jpg" })).toBeNull();
});

test("a run that stops early is reported instead of looking finished", async () => {
  mockServer(events.slice(0, 2));
  render(<DocFill />);
  fireEvent.click(await screen.findByRole("button", { name: "Try this example" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("connection was lost");
});

test("a connection that goes silent is reported", async () => {
  mockServer();
  const normal = global.fetch;
  global.fetch = jest.fn(async url => (url.endsWith("/fill/run")
    ? { ok: true, body: { getReader: () => ({ read: () => new Promise(() => {}) }) } } : normal(url)));
  render(<DocFill />);
  const button = await screen.findByRole("button", { name: "Try this example" });
  jest.useFakeTimers();
  try {
    fireEvent.click(button);
    await act(async () => {});
    await act(async () => { jest.advanceTimersByTime(100_000); });
    expect(screen.getByText(/connection was lost/)).toBeInTheDocument();
  } finally { jest.useRealTimers(); }
});

test("highlighting tolerates spacing and falls back to plain text", () => {
  const { container, rerender } = render(<p>{highlight("Give  three months’ notice", "three months' notice")}</p>);
  expect(container.querySelector("mark")).toHaveTextContent("three months’ notice");
  rerender(<p>{highlight("Something else", "a (b")}</p>);
  expect(container.querySelector("mark")).toBeNull();
});
