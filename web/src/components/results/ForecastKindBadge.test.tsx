// @vitest-environment happy-dom
// ForecastKindBadge.test.tsx — P34 badge tests.

import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import {
  ForecastKindBadge,
  FORECAST_KIND_COPY,
  forecastKindCopy,
} from "./ForecastKindBadge";

afterEach(() => {
  cleanup();
});

describe("ForecastKindBadge", () => {
  it("renders the label for each known kind", () => {
    for (const kind of ["live", "retrospective"] as const) {
      const { container } = render(<ForecastKindBadge kind={kind} />);
      const badge = container.querySelector(`[data-forecast-kind="${kind}"]`);
      expect(badge).not.toBeNull();
      expect(badge?.textContent).toContain(FORECAST_KIND_COPY[kind].label);
    }
  });

  it("shows the explanation only when showExplanation is set", () => {
    const without = render(<ForecastKindBadge kind="retrospective" />);
    expect(without.container.textContent).not.toContain(
      FORECAST_KIND_COPY.retrospective.explanation,
    );
    cleanup();
    const withExplanation = render(
      <ForecastKindBadge kind="retrospective" showExplanation />,
    );
    expect(withExplanation.container.textContent).toContain(
      FORECAST_KIND_COPY.retrospective.explanation,
    );
  });

  it("throws for an unknown kind", () => {
    expect(() => forecastKindCopy("other")).toThrow(
      /unknown forecast kind/,
    );
    expect(() => render(<ForecastKindBadge kind="other" />)).toThrow(
      /unknown forecast kind/,
    );
  });
});
