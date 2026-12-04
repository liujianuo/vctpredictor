// @vitest-environment happy-dom
// ReconciliationNote.test.tsx — P15 copy + DOM tests for the reconciliation
// note (plan item 2).
//
// The copy lives in the pure `reconciliationNote` function, so most
// assertions pin strings directly; the component render is checked to be a
// single `<p data-reconciliation-note>` with no additional chrome.

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import { ReconciliationNote, reconciliationNote } from "./ReconciliationNote";

describe("reconciliationNote — copy branches", () => {
  it("names both reasons for the n=10 case", () => {
    expect(reconciliationNote(10, 0.625, 30)).toBe(
      "The headline is averaged over 30 sampled vetos, while each listed " +
        "veto is calculated exactly, and the list shows only the 10 most " +
        "likely vetos (63% of all possible sequences). So the listed " +
        "figures will not match the headline exactly — the list is a " +
        "ranking, not a breakdown.",
    );
  });

  it("uses the singular 'single most likely veto' at n = 1", () => {
    const note = reconciliationNote(1, 0.16, 30);
    expect(note).toContain("the single most likely veto");
    expect(note).not.toContain("the 1 most likely");
  });

  it("has a coverage-free no-vetos variant that never says '0 most likely'", () => {
    const note = reconciliationNote(0, 0, 30);
    expect(note).toBe(
      "The headline is averaged over 30 sampled vetos. No vetos are " +
        "listed for this match.",
    );
    expect(note).not.toContain("0 most likely");
    expect(note).not.toContain("%");
  });

  it("floors tiny coverage at 'under 1%'", () => {
    expect(reconciliationNote(10, 0.004, 30)).toContain(
      "(under 1% of all possible sequences)",
    );
  });

  it("omits the sample number for sampleCount 0 and NaN", () => {
    expect(reconciliationNote(10, 0.625, 0)).toContain(
      "The headline is averaged over sampled vetos,",
    );
    expect(reconciliationNote(10, 0.625, Number.NaN)).toContain(
      "The headline is averaged over sampled vetos,",
    );
  });

  it("names both reasons in every branch and never uses addition/deficit wording", () => {
    const branches = [
      { topVetoCount: 10, note: reconciliationNote(10, 0.625, 30) },
      { topVetoCount: 1, note: reconciliationNote(1, 0.16, 30) },
      { topVetoCount: 0, note: reconciliationNote(0, 0, 30) },
      { topVetoCount: 10, note: reconciliationNote(10, 0.004, 0) },
    ];
    for (const { topVetoCount, note } of branches) {
      expect(note.toLowerCase()).toContain("sampled");
      if (topVetoCount <= 0) {
        // n = 0: the coverage phrase is allowed to be absent; the note
        // still names the coverage state ("no vetos are listed").
        expect(note.toLowerCase()).toContain("no vetos are listed");
      } else {
        // The exact-vs-sampled reason and the top-N coverage reason are
        // both present in every non-empty branch.
        expect(note).toContain("calculated exactly");
        expect(note).toContain("of all possible sequences");
      }
      expect(note).not.toMatch(/add(s)? up|sum|total|bug|error|inconsisten/i);
    }
  });
});

describe("ReconciliationNote — component", () => {
  it("renders one quiet paragraph with the copy", () => {
    const { container } = render(
      <ReconciliationNote
        topVetoCount={10}
        coverageMass={0.625}
        sampleCount={30}
      />,
    );
    const notes = container.querySelectorAll("[data-reconciliation-note]");
    expect(notes).toHaveLength(1);
    expect(notes[0].tagName).toBe("P");
    expect(container.textContent ?? "").toContain("not a breakdown");
  });
});
