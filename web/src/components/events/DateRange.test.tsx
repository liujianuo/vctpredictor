// @vitest-environment happy-dom
// DateRange.test.tsx — P41b date-range rendering tests.

import { cleanup, render } from "@testing-library/react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it } from "vitest";

import { DateRange } from "./DateRange";

afterEach(() => {
  cleanup();
});

describe("DateRange", () => {
  it("renders nothing when both endpoints are null", () => {
    const { container } = render(<DateRange start={null} end={null} />);
    expect(container.innerHTML).toBe("");
  });

  it("renders one date when one endpoint is null", () => {
    expect(
      renderToStaticMarkup(<DateRange start="2026-09-13T10:00:00" end={null} />),
    ).toContain("2026-09-13");
    expect(
      renderToStaticMarkup(<DateRange start={null} end="2026-09-14T10:00:00" />),
    ).toContain("2026-09-14");
  });

  it("renders one date when start and end are equal strings", () => {
    const markup = renderToStaticMarkup(
      <DateRange
        start="2026-09-13T10:00:00"
        end="2026-09-13T10:00:00"
      />,
    );
    expect(markup).toContain("2026-09-13");
    expect(markup).not.toContain("–");
  });

  it("renders one server date for different strings on the same day", () => {
    const markup = renderToStaticMarkup(
      <DateRange
        start="2027-01-15T12:00:00"
        end="2027-01-15T12:10:00"
      />,
    );
    expect(markup).toContain("2027-01-15");
    expect(markup).not.toContain("2027-01-15 –");
    expect(markup.match(/<time/g)).toHaveLength(1);
  });

  it("renders a single time element for same-day strings on the client", () => {
    const { container } = render(
      <DateRange
        start="2027-01-15T12:00:00"
        end="2027-01-15T12:10:00"
      />,
    );
    expect(container.querySelectorAll("time")).toHaveLength(1);
    expect(container.textContent ?? "").not.toContain("–");
  });

  it("renders two dates joined by an en dash with spaces", () => {
    const markup = renderToStaticMarkup(
      <DateRange
        start="2026-09-13T10:00:00"
        end="2026-09-14T10:00:00"
      />,
    );
    expect(markup).toContain("2026-09-13");
    expect(markup).toContain("2026-09-14");
    expect(markup).toContain(" – ");
  });

  it("keeps the en dash for different days on the client", () => {
    const { container } = render(
      <DateRange
        start="2026-09-13T10:00:00"
        end="2026-09-14T10:00:00"
      />,
    );
    expect(container.querySelectorAll("time")).toHaveLength(2);
    expect(container.textContent ?? "").toContain("–");
  });
});
