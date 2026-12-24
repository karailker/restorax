import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { logIn, needsApiKey } from "@/lib/api";

/** Asks for the API key once, when the server requires one. */
export function ApiKeyGate({ children }: { children: ReactNode }) {
  const [locked, setLocked] = useState<boolean>();
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    // An unreachable API is not a locked one: let the pages show their own errors.
    needsApiKey().then(setLocked, () => setLocked(false));
  }, []);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const apiKey = new FormData(event.currentTarget).get("apiKey") as string;
    // Check again after logging in: a browser drops the cookie if the API is on another site.
    const open = await logIn(apiKey)
      .then(async (ok) => ok && !(await needsApiKey()))
      .catch(() => false);
    if (open) setLocked(false);
    else setFailed(true);
  }

  if (locked === undefined) return null;
  if (!locked) return children;

  return (
    <form onSubmit={submit} className="mx-auto flex h-full max-w-sm flex-col justify-center gap-3 px-4">
      <Label htmlFor="apiKey">API key</Label>
      <Input id="apiKey" name="apiKey" type="password" autoComplete="current-password" required autoFocus />
      {failed && (
        <p role="alert" className="text-sm text-destructive">
          That did not work. Check the key, and that this page and the API are on the same site.
        </p>
      )}
      <Button type="submit">Continue</Button>
    </form>
  );
}
