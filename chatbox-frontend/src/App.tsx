import React, { useState } from "react";
import DocFill from "./DocFill";
import SignIn, { useAccount } from "./Auth";

export default function App() {
  const { user, signOut, error } = useAccount();
  const [open, setOpen] = useState(false);
  const signingIn = open && !user;
  return <>
    <DocFill user={user} signingIn={signingIn} onSignIn={() => setOpen(true)} onSignOut={() => { setOpen(false); signOut(); }}
      accountError={error} />
    {signingIn && <SignIn onClose={() => setOpen(false)} />}
  </>;
}
