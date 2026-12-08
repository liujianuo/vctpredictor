// @vitest-environment happy-dom
// Bo5Caveat.test.tsx — P19 tests for the experimental-format caveat
// (plan item 4b).

import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { Bo5Caveat, bo5CaveatText } from "./Bo5Caveat";

describe("bo5CaveatText", () => {
  it("returns the exact lead and body, pinned separately", () => {
    const { lead, body } = bo5CaveatText();
    expect(lead).toBe("Experimental format.");
    expect(body).toBe(
      "Best-of-five predictions rest on very few past best-of-five " +
        "series, so the series odds, scoreline distribution and veto " +
        "rankings below are untested for this format. Treat them as rough.",
    );
  });

  it("never says wrong/broken/error and hard-codes no observation count", () => {
    const { lead, body } = bo5CaveatText();
    const copy = `${lead} ${body}`;
    expect(copy).not.toMatch(/\b(wrong|broken|error)\b/i);
    expect(copy).not.toMatch(/\d/);
  });
});

describe("Bo5Caveat", () => {
  it("renders nothing when unvalidated is false", () => {
    const { container } = render(<Bo5Caveat unvalidated={false} />);
    expect(container.querySelector("[data-bo5-caveat]")).toBeNull();
    expect(container.innerHTML).toBe("");
  });

  it("renders one <p data-bo5-caveat> whose first child is <strong>", () => {
    const { container } = render(<Bo5Caveat unvalidated={true} />);
    const caveats = container.querySelectorAll("[data-bo5-caveat]");
    expect(caveats).toHaveLength(1);
    const caveat = caveats[0];
    expect(caveat.firstElementChild?.tagName).toBe("STRONG");
    expect(caveat.firstElementChild?.textContent).toBe("Experimental format.");
    expect(caveat.textContent).toContain("Best-of-five predictions rest");
  });
});
