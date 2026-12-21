"use client";

/*
 * RankedVetoList.tsx — the P13a Tier C container: the ten-item ranked veto
 * list and its cross-row keyboard mechanic (roadmap P13a;
 * presentation_layer.md §7.2 Tier C, §9 "Ten items is a scannable list, not
 * ten cards" and "The ranked veto list is the one bold element").
 *
 * ## Ordered list, one row per rank (assumption 14)
 *
 * `fixture.top_vetos` is genuinely ordered by rank, so this container renders
 * an `<ol>` (not P11's `<ul>`): a deliberate deviation from the `FixtureList`
 * precedent that the element name should match the semantics. Each
 * `RankedVetoRow` is keyed by `veto.rank` — stable and already 1-based — never
 * by array index.
 *
 * ## Cross-row roving focus (assumption 7)
 *
 * Native `Tab`/`Shift+Tab` order is left completely alone: every toggle button
 * is independently, natively focusable and no roving `tabindex` is introduced.
 * On top of that, `ArrowUp`/`ArrowDown`/`Home`/`End` move focus directly
 * between the rows' toggle buttons, wrapping at the ends (the WAI-ARIA APG
 * accordion keyboard enhancement). This container owns that mechanic because
 * it is the one place that knows about all the buttons.
 *
 * Ref plumbing: the container holds a `buttonRefs` array and a stable
 * `registerToggle` callback which each `RankedVetoRow` invokes with its index
 * and its toggle element (or `null` on unmount). Each row also receives the
 * container's `handleNavigate` as `onNavigate`; the row calls it for every
 * non-Escape key, and the handler computes the wrapped destination and calls
 * `.focus()` on it. No DOM handler is attached to the `<ol>` or the `<li>`
 * (keydown is handled on the interactive button itself, which also keeps the
 * elements free of a11y lint for non-interactive key handlers).
 *
 * ## Empty listing
 *
 * No committed fixture has an empty `top_vetos`; this is a defensive case.
 * An empty array renders an empty `<ol>` rather than `null`, keeping the list
 * semantics stable and avoiding a second render shape to test.
 */

import {
  useCallback,
  useRef,
  type JSX,
  type KeyboardEvent,
} from "react";

import type { RankedVeto } from "@/data/loadArtifact";

import { RankedVetoRow } from "./RankedVetoRow";

/** Props of the ranked veto list container (see the component doc). */
export interface RankedVetoListProps {
  /**
   * `fixture.top_vetos`: the ranked exact veto listing, already ordered by
   * `rank`. Rendered in the given order (never re-sorted) and keyed by
   * `veto.rank`. An empty array renders an empty `<ol>`.
   */
  vetos: RankedVeto[];
  /** Team A's display name, forwarded to every row. */
  teamAName: string;
  /** Team B's display name, forwarded to every row. */
  teamBName: string;
  /**
   * Team A's stable id, forwarded to every row for the expanded veto
   * sequence's acting-side swatches. Optional: omitted means no swatches.
   */
  teamAId?: string;
  /**
   * Team B's stable id, forwarded to every row alongside `teamAId`.
   * Optional.
   */
  teamBId?: string;
  /**
   * `fixture.scoreline_labels`: display labels parallel to every veto's
   * `series_probabilities`, forwarded unchanged to every row's expanded
   * detail (fixture-level, so identical for all ranks because `best_of` is
   * fixed).
   */
  scorelineLabels: string[];
}

/**
 * Renders the ranked veto list and owns the cross-row roving-focus mechanic
 * (see the top-of-file notes).
 *
 * @param props.vetos - The ranked exact veto entries, in rank order.
 * @param props.teamAName - Team A's display name.
 * @param props.teamBName - Team B's display name.
 * @param props.teamAId - Team A's stable id, forwarded to every row.
 * @param props.teamBId - Team B's stable id, forwarded to every row.
 * @param props.scorelineLabels - `fixture.scoreline_labels`, forwarded to
 *   every row.
 * @returns An `<ol>` with one `RankedVetoRow` (`<li>`) per entry, keyed by
 *   `veto.rank`. `ArrowDown`/`ArrowUp` move focus to the next/previous toggle
 *   and wrap at both ends; `Home`/`End` move to the first/last. The column's
 *   default Tab order is untouched.
 * @throws Nothing — the handler is a total function over the key value and the
 *   registered button array; `RankedVetoRow` is pure presentation.
 */
export function RankedVetoList({
  vetos,
  teamAName,
  teamBName,
  teamAId,
  teamBId,
  scorelineLabels,
}: RankedVetoListProps): JSX.Element {
  const buttonRefs = useRef<Array<HTMLButtonElement | null>>([]);

  /**
   * Registers (or clears) one row's toggle button in the cross-row focus
   * array. Stable across renders so it can be used as a ref-registration
   * callback without re-registering on every render.
   *
   * @param index - The row's 0-based position in `vetos`.
   * @param element - The row's toggle button, or `null` when it unmounts.
   * @returns Nothing.
   * @throws Nothing.
   */
  const registerToggle = useCallback(
    (index: number, element: HTMLButtonElement | null): void => {
      buttonRefs.current[index] = element;
    },
    [],
  );

  /**
   * Moves focus between toggle buttons for `ArrowUp`/`ArrowDown`/`Home`/`End`,
   * wrapping at the ends. Passed to every row as `onNavigate`; the row invokes
   * it for each non-Escape key with its own index, and any other key is
   * ignored. `preventDefault` stops the arrow keys from scrolling the page.
   *
   * @param event - The React keydown event from a row's toggle button.
   * @param index - The invoking row's 0-based position in `vetos`.
   * @returns Nothing.
   * @throws Nothing — the wrapped destination is computed from array bounds
   *   and `.focus()` is a no-op on a `null` ref.
   */
  function handleNavigate(
    event: KeyboardEvent<HTMLButtonElement>,
    index: number,
  ): void {
    const lastIndex = vetos.length - 1;
    let nextIndex: number;
    switch (event.key) {
      case "ArrowDown":
        nextIndex = index === lastIndex ? 0 : index + 1;
        break;
      case "ArrowUp":
        nextIndex = index === 0 ? lastIndex : index - 1;
        break;
      case "Home":
        nextIndex = 0;
        break;
      case "End":
        nextIndex = lastIndex;
        break;
      default:
        return;
    }

    event.preventDefault();
    buttonRefs.current[nextIndex]?.focus();
  }

  return (
    <ol className="flex flex-col">
      {vetos.map((veto, index) => (
        <RankedVetoRow
          key={veto.rank}
          veto={veto}
          teamAName={teamAName}
          teamBName={teamBName}
          teamAId={teamAId}
          teamBId={teamBId}
          scorelineLabels={scorelineLabels}
          index={index}
          registerToggle={registerToggle}
          onNavigate={handleNavigate}
        />
      ))}
    </ol>
  );
}
