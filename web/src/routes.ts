/*
 * routes.ts — the single home for frontend route-path construction.
 *
 * Route paths are shared between the components that render links into a
 * route (`FixtureRow`) and the route's own param/metadata builders
 * (`app/match/[matchId]/page.tsx` tests), so they live in this neutral
 * leaf module rather than inside either feature subtree. Keeping
 * `components/fixtures` out of `components/match-detail` (and vice versa)
 * avoids a sideways dependency between the two feature trees.
 */

/**
 * Builds the href for one match's detail page.
 *
 * Match ids are numeric strings in the wire contract, but the id is still
 * percent-encoded so a future non-numeric id cannot break the route or
 * produce an ambiguous URL. The trailing slash matches `next.config.ts`'s
 * `trailingSlash: true` (a static export resolves `/match/9101/` as the
 * `out/match/9101/index.html` directory path).
 *
 * @param matchId - The fixture's `match_id` wire value.
 * @returns The absolute-path href `/match/<encoded id>/`.
 * @throws URIError — from `encodeURIComponent` only for a malformed
 *   UTF-16 string (a lone surrogate). Match ids are numeric, so this
 *   cannot occur in practice.
 */
export function matchHref(matchId: string): string {
  return `/match/${encodeURIComponent(matchId)}/`;
}

/**
 * The absolute href of the methodology page (P21b).
 *
 * A constant (not a function) because the route has no parameters, and
 * the trailing slash matches `next.config.ts`'s `trailingSlash: true`.
 */
export const METHODOLOGY_HREF = "/methodology/";

/**
 * The absolute href of the Home page (P41b).
 *
 * A constant (not a function) because the route has no parameters, and
 * the trailing slash matches `next.config.ts`'s `trailingSlash: true`.
 */
export const HOME_HREF = "/";

/**
 * The absolute href of the Events index page (P41b).
 *
 * A constant (not a function) because the route has no parameters, and
 * the trailing slash matches `next.config.ts`'s `trailingSlash: true`.
 */
export const EVENTS_HREF = "/events/";

/**
 * The absolute href of the Past events index page (P41b).
 *
 * A constant (not a function) because the route has no parameters, and
 * the trailing slash matches `next.config.ts`'s `trailingSlash: true`.
 */
export const PAST_EVENTS_HREF = "/past/";

/**
 * Builds the href for one event's static detail page (P41b).
 *
 * Event keys are already URL-safe in the wire contract, but the key is
 * still percent-encoded so a future key containing a metacharacter cannot
 * break the route or produce an ambiguous URL. The trailing slash matches
 * `next.config.ts`'s `trailingSlash: true` (a static export resolves
 * `/events/3181/` as `out/events/3181/index.html`).
 *
 * @param key - The event's `key` wire value.
 * @returns The absolute-path href `/events/<encoded key>/`.
 * @throws URIError — from `encodeURIComponent` only for a malformed
 *   UTF-16 string (a lone surrogate). Event keys are ASCII-safe, so this
 *   cannot occur in practice.
 */
export function eventHref(key: string): string {
  return `/events/${encodeURIComponent(key)}/`;
}

/**
 * The absolute href of the methodology page's "past forecasts" anchor
 * (P34). Used by the Past events intro link and each result match page.
 */
export const PAST_FORECASTS_HREF = "/methodology/#past-forecasts";
