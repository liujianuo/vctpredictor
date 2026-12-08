/*
 * Bo5Caveat.tsx — the P19 best-of-five experimental-format caveat
 * (roadmap P19; presentation_layer.md §4.6).
 *
 * §4.6: "rendering a six-outcome distribution backed by two observations
 * without a caveat is worse than rendering nothing." The export ships a
 * per-fixture `bo5_unvalidated` flag (P5 D5) that no component consumed
 * until now. This component is the match-detail half of marking that flag
 * (the fixture list marks the row with `data-bo5-marker`).
 *
 * ## Mark, do not omit (D1)
 *
 * The weak link is the *series-format* layer (the Bo5 veto sequence and
 * its scoreline aggregation, backed by two Bo5 matches), not the per-map
 * model underneath, which is the same validated model that serves Bo3. So
 * the numbers are shown on purpose, with reduced confidence, rather than
 * hidden for exactly the high-stakes matches (playoffs and finals).
 *
 * ## Keyed on the flag, never on best_of (D2)
 *
 * The component branches on `fixture.bo5_unvalidated === true`, never on
 * `best_of === "Bo5"`. The export owns the derivation (AGENTS: derived
 * display quantities are computed in Python). Once Phase 8 validates Bo5,
 * the export emits `false` and this component needs no change.
 *
 * ## Copy lives in a pure function (D4)
 *
 * `bo5CaveatText()` returns the lead and body separately so tests pin the
 * copy — and the `<strong>` split — without rendering. The copy never says
 * "wrong"/"broken"/"error", and never hard-codes the observation count
 * ("two" is a v1 corpus fact that goes stale after Phase 8).
 */

import type { JSX } from "react";

/** The two halves of the caveat copy (see component doc). */
export interface Bo5CaveatCopy {
  /** The bolded lead sentence, including its full stop. */
  lead: string;
  /** The sentence body rendered after the lead. */
  body: string;
}

/**
 * Returns the caveat copy as a lead/body pair (see the top-of-file notes).
 *
 * @returns `{ lead, body }` — the `<strong>` lead and the plain body.
 * @throws Nothing.
 */
export function bo5CaveatText(): Bo5CaveatCopy {
  return {
    lead: "Experimental format.",
    body:
      "Best-of-five predictions rest on very few past best-of-five " +
      "series, so the series odds, scoreline distribution and veto " +
      "rankings below are untested for this format. Treat them as rough.",
  };
}

/** Props of the Bo5 caveat (see component doc). */
export interface Bo5CaveatProps {
  /**
   * `fixture.bo5_unvalidated`: when true, the fixture is a Bo5 whose
   * series-format layer is unvalidated, so the caveat renders.
   */
  unvalidated: boolean;
}

/**
 * Renders the experimental-format caveat above the match numbers.
 *
 * @param props.unvalidated - `fixture.bo5_unvalidated`.
 * @returns A quiet `<p data-bo5-caveat>` with the lead in `<strong>` when
 *   `unvalidated` is true, or `null` when it is false. The box styling
 *   matches `StaleArtifactBanner`; there is deliberately no live-region
 *   role or landmark (the content is static).
 * @throws Nothing — `bo5CaveatText` is total and pure.
 */
export function Bo5Caveat({
  unvalidated,
}: Bo5CaveatProps): JSX.Element | null {
  if (!unvalidated) {
    return null;
  }
  const { lead, body } = bo5CaveatText();
  return (
    <p
      data-bo5-caveat
      className="max-w-prose border border-border bg-surface-raised p-4 text-sm"
    >
      <strong>{lead}</strong> {body}
    </p>
  );
}
