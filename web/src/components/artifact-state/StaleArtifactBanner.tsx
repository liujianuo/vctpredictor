"use client";

/*
 * StaleArtifactBanner.tsx — the P16 client-side stale-artifact banner
 * (roadmap P16; presentation_layer.md §3 "a silent workflow failure means
 * silently stale data").
 *
 * ## Why staleness is judged on the client, not at build time (decision D1)
 *
 * Under `output: "export"` the HTML is built once and served unchanged. If
 * staleness were computed at build time, a pipeline whose export broke would
 * keep serving a "fresh" page forever, because the last good build saw a new
 * artifact — exactly the failure the banner exists to catch. The banner must
 * therefore compare `generated_at` with the time the *viewer* loads the page.
 *
 * The mechanism reuses the decision-G pattern from `FixtureTimestamp.tsx`: a
 * `"use client"` leaf using `useSyncExternalStore`. `getServerSnapshot`
 * returns the empty string, so the server render and the hydration render
 * are identical and render no banner; `getSnapshot` computes the banner text
 * (or the empty string when fresh) on the client. Strings compare by value,
 * and the floored day count / date only change once per day, so the store
 * cannot loop. The `useEffect` + `setState` pattern is deliberately avoided
 * because this repo's `react-hooks/set-state-in-effect` lint rule rejects
 * it.
 *
 * Consequence: without JavaScript there is no banner. This is accepted —
 * P25 owns the always-visible `generated_at` freshness line, which works
 * without JavaScript.
 *
 * ## Accessibility
 *
 * The banner uses `role="status"` (a polite live region), never
 * `role="alert"`: the warning is not urgent and must not interrupt
 * screen-reader users. It also must not rely on colour alone — the text
 * carries the meaning — so a border/card treatment plus the sentence is the
 * whole presentation.
 */

import { useSyncExternalStore, type JSX } from "react";

import { isArtifactStale, staleBannerText } from "./staleness";

/** Props of the stale-artifact banner (see component doc). */
export interface StaleArtifactBannerProps {
  /**
   * The artifact's `generated_at` wire value (normally an offset-less ISO
   * string, read as UTC by `parseNaiveUtc` inside `staleness.ts`).
   */
  generatedAt: string;
}

/**
 * No-op subscription for `useSyncExternalStore`. The client snapshot is a
 * pure function of the prop and `Date.now()` and there is no external event
 * to observe, so nothing is subscribed to; React only requires a stable
 * function identity that returns an unsubscribe callback. Defined at module
 * scope so its identity never changes between renders.
 *
 * @returns An unsubscribe callback that does nothing.
 * @throws Nothing.
 */
function subscribeToNothing(): () => void {
  return () => {};
}

/**
 * Renders the stale-artifact warning only when the artifact is stale as
 * judged against the viewer's clock (decision D1; see top-of-file note).
 *
 * @param props.generatedAt - The artifact's `generated_at` wire value.
 * @returns A `<p>` with `role="status"` and the stable
 *   `data-stale-artifact-banner` attribute when the artifact is stale on the
 *   client, or `null` otherwise — including the entire server render, whose
 *   snapshot is always the empty string (so the static-export HTML never
 *   contains the banner).
 * @throws Nothing — `staleness.ts` helpers are total over string/number
 *   inputs and never throw for reachable inputs.
 */
export function StaleArtifactBanner({
  generatedAt,
}: StaleArtifactBannerProps): JSX.Element | null {
  // getServerSnapshot runs during SSR and hydration and returns the empty
  // string; the client getSnapshot evaluates the real clock and returns either
  // the banner text (stale) or the empty string (fresh). Both are strings, so
  // React's value comparison is stable: the floored day count and date only
  // change once per day, so the snapshot cannot thrash between renders.
  const bannerText = useSyncExternalStore(
    subscribeToNothing,
    () => {
      const nowMs = Date.now();
      return isArtifactStale(generatedAt, nowMs)
        ? staleBannerText(generatedAt, nowMs)
        : "";
    },
    () => "",
  );

  if (bannerText === "") {
    return null;
  }

  return (
    <p
      role="status"
      data-stale-artifact-banner
      className="max-w-prose border border-border bg-surface-raised p-4 text-sm"
    >
      {bannerText}
    </p>
  );
}
