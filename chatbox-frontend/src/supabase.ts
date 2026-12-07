import { createClient } from "@supabase/supabase-js";

const url = process.env.REACT_APP_SUPABASE_URL;
const key = process.env.REACT_APP_SUPABASE_PUBLISHABLE_KEY;

export const supabase = url && key ? createClient(url, key) : null;

export async function apiFetch(url: string, options: RequestInit = {}, allowGuest = false) {
  if (allowGuest && !supabase) return fetch(url, options);
  if (!supabase) throw new Error("Sign-in is not configured.");
  const { data, error } = await supabase.auth.getSession();
  if (!error && !data.session && allowGuest) return fetch(url, options);
  if (error || !data.session) throw new Error("Please sign in again.");
  const headers = new Headers(options.headers);
  headers.set("Authorization", `Bearer ${data.session.access_token}`);
  return fetch(url, { ...options, headers });
}
