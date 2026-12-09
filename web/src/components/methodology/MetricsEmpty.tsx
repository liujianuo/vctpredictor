/*
 * MetricsEmpty.tsx — the "no metrics published" empty state (P21b, D4).
 */

import type { JSX } from "react";

/**
 * Renders the metrics empty state.
 *
 * @returns One muted `<p data-metrics-empty>` explaining that the numbers
 *   have not been published for this build yet.
 * @throws Nothing — pure static copy.
 */
export function MetricsEmpty(): JSX.Element {
  return (
    <p data-metrics-empty className="text-sm text-muted">
      Held-out evaluation numbers have not been published for this build
      yet.
    </p>
  );
}
