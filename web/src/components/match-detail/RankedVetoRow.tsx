"use client";

/*
 * RankedVetoRow.tsx — one collapsed row of the P13a ranked veto list, plus
 * its disclosure toggle and its expanded P13b detail panel (roadmap P13a;
 * presentation_layer.md §7.2 Tier C: "Collapsed: rank, `veto_probability`,
 * the maps played (picks and decider in play order), `p_a_wins_series` for
 * this veto, and a flag when it flips the favourite.").
 *
 * ## What is collapsed vs expanded (assumptions 3–5)
 *
 * The five always-visible summary fields render OUTSIDE the toggle/panel
 * structure, because §9 requires the collapsed row to carry enough to
 * compare entries "without expanding": the rank (`veto.rank`), the veto's
 * `veto_probability` (one-decimal percent), the played maps in play order
 * (`veto.per_map.map((m) => m.map_name)`, NEVER `veto.actions` — the
 * seven-step sequence is the expanded content, assumption 3), this veto's
 * `p_a_wins_series` (favourite name + whole percent, reusing
 * `SeriesHeadline`'s helpers, assumption 9), and, only when
 * `veto.favorite_flips` is true, a flip indicator (assumption 10). The
 * toggle only reveals the ADDITIONAL expanded detail, it does not gate the
 * summary.
 *
 * As of P13b the panel body is the real `RankedVetoDetail` (sequence, then
 * per-map, then scoreline). The panel remains a real, addressable DOM node
 * (an `id` the toggle's `aria-controls` references, hidden with the HTML
 * `hidden` attribute) and `RankedVetoDetail` carries no focusable content,
 * so the disclosure mechanics below are unchanged from P13a. P25 removed
 * the `role="region"`/`aria-labelledby` pair from this panel: a `region`
 * with a label is a *landmark*, and one landmark per veto row — every one
 * named "Show detail" — fails the `landmark-unique` rule (the panel is an
 * inline disclosure, not a document region).
 *
 * ## `aria-expanded` lives on the toggle `<button>` (assumption 5)
 *
 * The row's own toggle carries `aria-expanded`; it is never placed on the
 * `<li>` wrapper or a non-interactive `<div>`. The panel is hidden with the
 * HTML `hidden` attribute rather than removed from the tree, so the toggle's
 * `aria-controls` target always exists and its content stays available to
 * assistive tech that queries the hidden subtree.
 *
 * ## Rows expand independently (assumption 6)
 *
 * `open` is local, uncontrolled state: there is no accordion-style
 * auto-collapse of the other rows. A reader may keep two or three rows open
 * to compare their expanded detail.
 *
 * ## Keyboard ownership (assumptions 7–8)
 *
 * The row owns only its own `Escape`: while focus is on its toggle, `Escape`
 * collapses the row and returns focus to the toggle. The expanded detail
 * contains no focusable elements (an ordered list, chart figures and SVG),
 * so the toggle is still the only focus origin. The cross-row
 * `ArrowUp`/`ArrowDown`/`Home`/`End` roving mechanic is owned by
 * `RankedVetoList` and invoked through the `onNavigate` callback the
 * container passes down; the row's button handler calls it for every
 * non-Escape key so the list can move focus. The container also receives the
 * toggle ref via `registerToggle` so it can call `.focus()` on the
 * destination button.
 *
 * ## Formatting reuse and the flip flag (assumptions 9–10)
 *
 * `favouriteSide`/`formatPercent` are imported from the sibling
 * `SeriesHeadline` file (the same subtree-internal reuse P12 established)
 * and `veto_probability` uses the one-decimal-percent convention
 * `FavouriteFlipNote` set for the identical field, via the local
 * `formatVetoProbability` helper. `veto.favorite_flips` is read directly and
 * is never recomputed from the probabilities.
 *
 * ## The accent token (assumption 11)
 *
 * `--vct-color-accent` is spent on exactly ONE restrained element here: the
 * flip-favourite indicator, the row's exceptional content claim. The rank is
 * rendered as a plain labelled data field ("Rank 3"), NOT a numbered marker
 * and NOT accented — §9 reserves sequential numbering for the veto sequence
 * (which the expanded `VetoActionSequence` now provides) and forbids
 * ornamenting a ranking with it (tokens.md "Numbered markers"). `text-accent`
 * is therefore the only accent utility in this subtree.
 */

import { useId, useRef, useState, type JSX, type KeyboardEvent } from "react";

import { SideSwatch } from "@/components/team";
import type { RankedVeto } from "@/data/loadArtifact";

import { RankedVetoDetail } from "./RankedVetoDetail";
import { favouriteSide, formatPercent } from "./SeriesHeadline";

/** Props of one ranked-veto row (see the component doc). */
export interface RankedVetoRowProps {
  /**
   * The ranked veto to render: one entry of `Fixture.top_vetos`. This row
   * reads `rank`, `veto_probability`, `per_map`, `p_a_wins_series` and
   * `favorite_flips` for its summary, and forwards the whole value to
   * `RankedVetoDetail`, which reads `actions`, `per_map` and
   * `series_probabilities` for the expanded panel.
   */
  veto: RankedVeto;
  /** Team A's display name (position, not favourite). */
  teamAName: string;
  /** Team B's display name (position, not favourite). */
  teamBName: string;
  /**
   * Team A's stable id, forwarded to `RankedVetoDetail` and on to
   * `VetoActionSequence` so each ban/pick step can show the acting side's
   * colour swatch. Optional: without it the sequence renders no swatches.
   */
  teamAId?: string;
  /**
   * Team B's stable id, forwarded alongside `teamAId` for the sequence's
   * acting-side swatches. Optional.
   */
  teamBId?: string;
  /**
   * `fixture.scoreline_labels`: display labels parallel to the veto's
   * `series_probabilities`, forwarded unchanged to `RankedVetoDetail` for its
   * scoreline section. Required so the expanded panel's labels are always the
   * fixture's own positional labels, never re-derived.
   */
  scorelineLabels: string[];
  /**
   * This row's 0-based position in the parent list, used only to place the
   * row's toggle button into `RankedVetoList`'s cross-row focus array.
   */
  index: number;
  /**
   * Ref-registration callback owned by `RankedVetoList`: the row calls it
   * with its `index` and its toggle element (or `null` on unmount) so the
   * list can move focus across rows for the Arrow/Home/End mechanic. The
   * callback must be stable; it must not throw.
   */
  registerToggle: (index: number, element: HTMLButtonElement | null) => void;
  /**
   * Cross-row roving-focus callback owned by `RankedVetoList`, invoked with
   * this row's keydown event and index for every key the row does NOT own
   * (everything except `Escape`). The list either moves focus to the wrapped
   * destination toggle (`ArrowUp`/`ArrowDown`/`Home`/`End`) or ignores the
   * key. Must be stable and must not throw.
   */
  onNavigate: (event: KeyboardEvent<HTMLButtonElement>, index: number) => void;
}

/**
 * Formats a veto's exact joint probability as a one-decimal percent, e.g.
 * 0.11 -> "11.0%".
 *
 * Veto joint probabilities are small (often a few percent), so whole-percent
 * rounding would erase most of their information — the same convention
 * `FavouriteFlipNote` established for this exact field. Kept local to avoid
 * coupling this file to `FavouriteFlipNote`, matching the subtree-internal
 * duplication precedent P12 used for the shared helpers.
 *
 * @param probability - `RankedVeto.veto_probability`, normally in [0, 1].
 * @returns `${(probability * 100).toFixed(1)}%` for the schema-guaranteed
 *   finite number.
 * @throws Nothing — `Number.prototype.toFixed` cannot throw for the
 *   schema-guaranteed finite value.
 */
function formatVetoProbability(probability: number): string {
  return `${(probability * 100).toFixed(1)}%`;
}

/**
 * Renders a veto's played maps in play order for the collapsed row.
 *
 * Reads `veto.per_map` (the wire's "this veto's played maps, in play order")
 * and never `veto.actions`, so no sequential structure leaks into the
 * collapsed row (§9; assumption 3). `per_map` is legitimately empty for every
 * `dev_artifact.json` listing, so an empty list renders an em dash rather
 * than a blank slot.
 *
 * @param veto - The ranked veto whose played maps are listed.
 * @returns The comma-joined `map_name`s in `per_map` order, or `"—"` when
 *   the listing is empty.
 * @throws Nothing.
 */
function mapsPlayedLabel(veto: RankedVeto): string {
  const names = veto.per_map.map((map) => map.map_name);
  return names.length === 0 ? "—" : names.join(", ");
}

/**
 * Renders one ranked veto as a collapsed list row with its disclosure toggle
 * and expanded `RankedVetoDetail` panel (see the top-of-file notes for scope,
 * keyboard ownership, formatting and accent decisions).
 *
 * @param props.veto - The ranked veto record to render.
 * @param props.teamAName - Team A's display name.
 * @param props.teamBName - Team B's display name.
 * @param props.teamAId - Team A's stable id, forwarded for the sequence's
 *   acting-side swatches.
 * @param props.teamBId - Team B's stable id, forwarded for the sequence's
 *   acting-side swatches.
 * @param props.scorelineLabels - `fixture.scoreline_labels`, forwarded to the
 *   expanded panel's scoreline section.
 * @param props.index - This row's 0-based position in the list; forwarded to
 *   `registerToggle` and `onNavigate`.
 * @param props.registerToggle - The list's stable toggle-ref registration
 *   callback.
 * @param props.onNavigate - The list's cross-row roving-focus callback,
 *   invoked for non-Escape keys.
 * @returns An `<li>` (must be placed inside the `RankedVetoList` `<ol>`)
 *   carrying the five always-visible summary fields, the conditional flip
 *   indicator, a `<button aria-expanded aria-controls>` toggle whose visible
 *   text switches between "Show detail" and "Hide detail", and a
 *   hidden panel (no landmark role) whose body is `RankedVetoDetail`.
 *   Team names use the A/B swatch+position+label channel; the flip
 *   indicator is the row's single accent application.
 * @throws Error — propagated from `RankedVetoDetail` when the veto's vectors
 *   are malformed or a ban/pick step has no team (the row itself reads only
 *   total functions; `onNavigate` is required not to throw).
 */
export function RankedVetoRow({
  veto,
  teamAName,
  teamBName,
  teamAId,
  teamBId,
  scorelineLabels,
  index,
  registerToggle,
  onNavigate,
}: RankedVetoRowProps): JSX.Element {
  const [open, setOpen] = useState(false);
  const toggleRef = useRef<HTMLButtonElement | null>(null);
  // useId()-derived ids (matching P10's existing precedent) keep the
  // toggle/panel association unique across the ten rows on one page.
  const panelId = useId();
  const buttonId = useId();

  const side = favouriteSide(veto.p_a_wins_series);

  /**
   * Handles keydown on the row's toggle button. Owns only `Escape` (collapse
   * + return focus to the toggle); every other key is handed to
   * `RankedVetoList`'s `onNavigate` callback, which owns the
   * `ArrowUp`/`ArrowDown`/`Home`/`End` roving mechanic. `RankedVetoDetail`
   * contains no focusable content, so the toggle is still the only focus
   * origin on this panel.
   *
   * @param event - The React keydown event from the toggle button.
   * @returns Nothing.
   * @throws Nothing — `onNavigate` is required not to throw.
   */
  function handleKeyDown(event: KeyboardEvent<HTMLButtonElement>): void {
    if (event.key !== "Escape") {
      onNavigate(event, index);
      return;
    }
    if (!open) {
      return;
    }
    event.preventDefault();
    setOpen(false);
    // Focus is already on the toggle here; the explicit refocus keeps the
    // contract true if the panel ever gains focusable content.
    toggleRef.current?.focus();
  }

  return (
    <li className="flex flex-col gap-2 border-b border-border py-4">
      {/* Always-visible summary, deliberately outside the toggle/panel
          structure so it stays scannable without expanding (assumption 5). */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-baseline sm:justify-between sm:gap-6">
        <div className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:gap-4">
          <span className="text-sm font-semibold">Rank {veto.rank}</span>
          <span className="text-sm text-muted">
            Veto probability {formatVetoProbability(veto.veto_probability)}
          </span>
        </div>
        <div className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-end sm:gap-4">
          <span className="text-sm text-muted">
            Plays: {mapsPlayedLabel(veto)}
          </span>
          {side === "even" ? (
            <span className="text-sm">
              Even matchup — {formatPercent(0.5)}
            </span>
          ) : (
            <span className="text-sm">
              <span data-side={side}>
                <SideSwatch side={side} />
                {side === "a" ? teamAName : teamBName}
              </span>{" "}
              favoured —{" "}
              {formatPercent(
                side === "a" ? veto.p_a_wins_series : 1 - veto.p_a_wins_series,
              )}
            </span>
          )}
        </div>
      </div>

      {/* The flag is read directly, never recomputed (assumption 10), and the
          indicator is the single --vct-color-accent application (assumption
          11): visible text supplies the label channel, accent the emphasis. */}
      {veto.favorite_flips ? (
        <p className="text-sm font-medium text-accent">
          Flips the favourite
          {side === "even"
            ? null
            : ` — ${side === "a" ? teamAName : teamBName} favoured`}
        </p>
      ) : null}

      <div className="flex flex-col gap-1">
        <button
          type="button"
          id={buttonId}
          aria-expanded={open}
          aria-controls={panelId}
          onClick={() => setOpen((value) => !value)}
          onKeyDown={handleKeyDown}
          ref={(element) => {
            toggleRef.current = element;
            registerToggle(index, element);
          }}
          className="self-start text-sm underline decoration-dotted underline-offset-2"
        >
          {open ? "Hide detail" : "Show detail"}
        </button>
        {/* The P13b expanded detail. The disclosure wiring around it
            (id/hidden) is untouched from P13a; no display utility is on
            this node, so the HTML `hidden` attribute is what hides it. */}
        <div
          id={panelId}
          hidden={!open}
          className="pt-2 text-sm text-muted"
        >
          <RankedVetoDetail
            veto={veto}
            teamAName={teamAName}
            teamBName={teamBName}
            teamAId={teamAId}
            teamBId={teamBId}
            scorelineLabels={scorelineLabels}
          />
        </div>
      </div>
    </li>
  );
}
