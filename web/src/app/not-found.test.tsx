// @vitest-environment happy-dom
// not-found.test.tsx — P25 designed 404 page test (plan item 8).

import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import NotFound from "./not-found";

describe("NotFound", () => {
  it("renders the heading, explanation and home link", () => {
    const { container } = render(<NotFound />);
    expect(container.querySelector("h1")?.textContent).toBe("Match not found");
    expect(container.textContent).toContain("drops off");
    const link = container.querySelector("a");
    expect(link?.getAttribute("href")).toBe("/");
    expect(link?.textContent).toBe("See upcoming fixtures");
  });
});
