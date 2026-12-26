"use client";

import { useEffect, useState } from "react";

/**
 * Load async data keyed by `deps`. State is tagged with the key it was loaded for, so
 * a dep change reports `loading` immediately without a synchronous setState in the effect.
 */
export function useLoad<T>(load: (signal: AbortSignal) => Promise<T>, deps: unknown[]) {
  const [state, setState] = useState<{ data: T | null; error: unknown; key: string }>({
    data: null,
    error: null,
    key: "",
  });
  const [attempt, setAttempt] = useState(0);
  const key = JSON.stringify([...deps, attempt]);

  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal)
      .then((data) => setState({ data, error: null, key }))
      .catch((error) => {
        if (!(error instanceof DOMException && error.name === "AbortError")) setState({ data: null, error, key });
      });
    return () => controller.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const fresh = state.key === key;
  return {
    data: state.data,
    error: fresh ? state.error : null,
    loading: !fresh,
    retry: () => setAttempt((a) => a + 1),
  };
}
