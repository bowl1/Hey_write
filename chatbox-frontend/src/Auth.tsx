import React, { useEffect, useRef, useState } from "react";
import type { User } from "@supabase/supabase-js";
import { supabase } from "./supabase";
import { Alert, Button, SignInDialog } from "./docfill-style";

export type Account = { id: string; email?: string };

export function useAccount() {
  const [user, setUser] = useState<Account | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!supabase) return;
    let active = true;
    let changed = false;
    // Keep the same object while the account is the same: tokens refresh every hour.
    const accept = (next?: User | null) => active && setUser(old =>
      old?.id === next?.id ? old : next ? { id: next.id, email: next.email } : null);
    const { data: { subscription } } = supabase.auth.onAuthStateChange((_event, session) => {
      changed = true;
      accept(session?.user);
    });
    supabase.auth.getSession().then(({ data }) => { if (!changed) accept(data.session?.user); }).catch(() => {});
    return () => { active = false; subscription.unsubscribe(); };
  }, []);

  async function signOut() {
    setError("");
    const { error: problem } = await supabase!.auth.signOut();
    if (problem) setError("You could not be signed out. Please try again.");
  }
  return { user, signOut, error };
}

export default function SignIn({ onClose }: { onClose: () => void }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [signUp, setSignUp] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const element = dialog.current;
    if (!element || element.open) return;
    if (element.showModal) element.showModal(); else element.setAttribute("open", "");
  }, []);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!supabase) return;
    setBusy(true); setMessage(""); setError("");
    try {
      const { error: problem } = signUp
        ? await supabase.auth.signUp({ email, password, options: { emailRedirectTo: window.location.origin } })
        : await supabase.auth.signInWithPassword({ email, password });
      if (problem) throw problem;
      if (signUp) {
        setSignUp(false);
        setMessage("Check your email to confirm your account, then sign in here. Keep this page open so your form is not lost.");
      }
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Sign-in failed. Please try again.");
    } finally { setBusy(false); }
  }

  return <SignInDialog ref={dialog} aria-label={signUp ? "Create an account" : "Sign in"} onClose={onClose}>
    <h2>{signUp ? "Create an account" : "Sign in"}</h2>
    <p>You only need an account to save forms and open them again.</p>
    {!supabase ? <Alert role="alert">Sign-in is not available right now.</Alert> : <form onSubmit={submit}>
      <label htmlFor="email">Email</label>
      <input id="email" type="email" autoComplete="email" required value={email} onChange={e => setEmail(e.target.value)} />
      <label htmlFor="password">Password</label>
      <input id="password" type="password" autoComplete={signUp ? "new-password" : "current-password"} minLength={6} required
        value={password} onChange={e => setPassword(e.target.value)} />
      {error && <Alert role="alert">{error}</Alert>}
      {message && <p role="status">{message}</p>}
      <Button $primary type="submit" disabled={busy}>{busy ? "Please wait…" : signUp ? "Create account" : "Sign in"}</Button>
    </form>}
    <footer>
      <Button type="button" disabled={busy} onClick={() => { setSignUp(!signUp); setMessage(""); setError(""); }}>
        {signUp ? "I have an account" : "Create an account"}</Button>
      <Button type="button" disabled={busy} onClick={onClose}>Cancel</Button>
    </footer>
  </SignInDialog>;
}
