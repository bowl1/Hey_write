import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { TextDecoder, TextEncoder } from "util";
import App from "./App";
import { apiFetch, supabase } from "./supabase";

jest.mock("./supabase", () => ({
  apiFetch: jest.fn(),
  supabase: { auth: {
    getSession: jest.fn(), onAuthStateChange: jest.fn(),
    signInWithPassword: jest.fn(), signUp: jest.fn(), signOut: jest.fn(),
  } },
}));
Object.assign(global, { TextDecoder });

const answer = { slot_id: "S1", kind: "fact", status: "verified", value: "Vera", suggestion: "", note: "", problem: "", calculation: "", citations: [], alternatives: [] };
const events = [
  { type: "template", name: "form.docx", slots: [{ id: "S1", label: "Child", column: "p:Child", group: "fields", group_label: "Details", ref: "p:0:0" }] },
  { type: "answers", answers: [answer] }, { type: "done" }];
const A = { user: { id: "a", email: "a@example.com" } };
let authChanged;

beforeEach(() => {
  jest.resetAllMocks();
  supabase.auth.getSession.mockResolvedValue({ data: { session: null } });
  supabase.auth.onAuthStateChange.mockImplementation(callback => {
    authChanged = callback;
    return { data: { subscription: { unsubscribe: jest.fn() } } };
  });
  supabase.auth.signOut.mockResolvedValue({ error: null });
  apiFetch.mockImplementation(async (url, options = {}) => options.method === "POST"
    ? { ok: true, json: async () => ({ id: "f1" }) } : { ok: true, json: async () => [] });
  global.fetch = jest.fn(async url => {
    if (url.endsWith("/samples")) return { ok: true, json: async () => [{ id: "x", title: "X", description: "", template: "form.docx", files: [] }] };
    const chunks = [new TextEncoder().encode(events.map(e => JSON.stringify(e)).join("\n") + "\n")];
    return { ok: true, body: { getReader: () => ({ read: async () => (chunks.length ? { done: false, value: chunks.shift() } : { done: true }) }) } };
  });
});

async function fillAsGuest() {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "Try this example" }));
  await screen.findByText("Every blank has an answer");
}

function enter(button) {
  const dialog = within(screen.getByRole("dialog"));
  fireEvent.change(dialog.getByLabelText("Email"), { target: { value: "a@example.com" } });
  fireEvent.change(dialog.getByLabelText("Password"), { target: { value: "password123" } });
  fireEvent.click(dialog.getByRole("button", { name: button }));
}

test("a guest fills in a form without an account, and signing in saves it without losing it", async () => {
  supabase.auth.signInWithPassword.mockResolvedValue({ error: null });
  await fillAsGuest();
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(apiFetch).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  enter("Sign in");
  await waitFor(() => expect(supabase.auth.signInWithPassword).toHaveBeenCalledWith({ email: "a@example.com", password: "password123" }));
  act(() => authChanged("SIGNED_IN", A));
  expect(await screen.findByRole("button", { name: "Saved" })).toBeDisabled();
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(screen.getByText("Vera")).toBeInTheDocument();
  const [, options] = apiFetch.mock.calls.find(([, o]) => o?.method === "POST");
  expect(options.body.get("sample_id")).toBe("x");
  expect(JSON.parse(options.body.get("result")).answers.S1.value).toBe("Vera");
  // A later change is saved to the same form.
  fireEvent.click(screen.getByRole("button", { name: /Vera/ }));
  fireEvent.change(screen.getByLabelText("Your answer"), { target: { value: "Vera T." } });
  fireEvent.click(screen.getByRole("button", { name: "Save answer" }));
  fireEvent.click(screen.getByRole("button", { name: "Save changes" }));
  await screen.findByRole("button", { name: "Saved" });
  expect(apiFetch.mock.calls.filter(([url, o]) => o?.method === "PUT" && url.endsWith("/fills/f1"))).toHaveLength(1);
  // Signing out leaves nothing of the account on the screen.
  act(() => authChanged("SIGNED_OUT", null));
  expect(screen.queryByText("Vera T.")).toBeNull();
  expect(screen.queryByText("form.docx", { selector: "span" })).toBeNull();
});

test("closing the sign-in window cancels the save, and a later sign-in does not save", async () => {
  await fillAsGuest();
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  act(() => authChanged("SIGNED_IN", A));
  await waitFor(() => expect(apiFetch).toHaveBeenCalled());
  expect(apiFetch.mock.calls.some(([, o]) => o?.method === "POST")).toBe(false);
  expect(screen.getByRole("button", { name: "Save" })).toBeEnabled();
});

test("saved forms can be opened and deleted", async () => {
  supabase.auth.getSession.mockResolvedValue({ data: { session: A } });
  const result = { slots: events[0].slots, answers: { S1: answer }, failed: {}, edits: { S1: "Mira" }, law: null };
  apiFetch.mockImplementation(async url => ({ ok: true, blob: async () => new Blob(["x"]),
    json: async () => url.endsWith("/fills") ? [{ id: "f1", name: "form.docx", updated_at: "2026-12-25T10:00:00Z" }] : { result } }));
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "Open form.docx" }));
  expect(await screen.findByText("Mira")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Saved" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "All forms" }));
  window.confirm = jest.fn(() => true);
  fireEvent.click(screen.getByRole("button", { name: "Delete form.docx" }));
  await waitFor(() => expect(screen.queryByRole("button", { name: "Open form.docx" })).toBeNull());
  expect(apiFetch).toHaveBeenCalledWith(expect.stringMatching(/fills\/f1$/), { method: "DELETE" });
});

test("sign-in errors and email confirmation are explained", async () => {
  supabase.auth.signInWithPassword.mockResolvedValue({ error: new Error("Invalid login credentials") });
  supabase.auth.signUp.mockResolvedValue({ error: null });
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  enter("Sign in");
  expect(await screen.findByText("Invalid login credentials")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Create an account" }));
  enter("Create account");
  expect(await screen.findByText(/Check your email to confirm/)).toBeInTheDocument();
});
