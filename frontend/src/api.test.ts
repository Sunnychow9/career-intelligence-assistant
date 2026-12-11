import { describe, expect, it } from "vitest";
import { parseSse } from "./api";

describe("parseSse", () => {
  it("parses complete events and keeps the partial remainder", () => {
    const buf = 'event: delta\ndata: {"text":"Hel"}\n\nevent: delta\ndata: {"text":"lo"}\n\nevent: do';
    const { events, rest } = parseSse(buf);
    expect(events).toEqual([
      { event: "delta", data: { text: "Hel" } },
      { event: "delta", data: { text: "lo" } },
    ]);
    expect(rest).toBe("event: do");
  });

  it("returns nothing for an incomplete first event", () => {
    expect(parseSse('event: meta\ndata: {"a"')).toEqual({ events: [], rest: 'event: meta\ndata: {"a"' });
  });
});
