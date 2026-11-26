import { describe, expect, it } from "vitest";
import { highlightLines, parseCitation } from "./highlight";

describe("highlightLines", () => {
  it("keeps one entry per source line, including blank lines", () => {
    const code = "def a():\n\n    return 1";
    const lines = highlightLines(code, "python");
    expect(lines).toHaveLength(3);
    expect(lines[1]).toBe("");
  });

  it("closes and reopens spans that cross line breaks", () => {
    const lines = highlightLines('x = """first\nsecond"""', "python");
    expect(lines).toHaveLength(2);
    for (const line of lines) {
      expect((line.match(/<span/g) ?? []).length).toBe((line.match(/<\/span>/g) ?? []).length);
    }
    expect(lines[1]).toContain("second");
  });

  it("escapes plain text", () => {
    expect(highlightLines("a < b", "not-a-language")).toEqual(["a &lt; b"]);
  });
});

describe("parseCitation", () => {
  it("parses ranges, single lines and en dashes", () => {
    expect(parseCitation("src/app/main.py:12-40")).toEqual({ path: "src/app/main.py", start: 12, end: 40 });
    expect(parseCitation("main.py:7")).toEqual({ path: "main.py", start: 7, end: 7 });
    expect(parseCitation("web/App.tsx:40–12")).toEqual({ path: "web/App.tsx", start: 12, end: 40 });
  });

  it("ignores things that are not citations", () => {
    expect(parseCitation("self.get_signature(value)")).toBeNull();
    expect(parseCitation("http://x:80")).toBeNull();
    expect(parseCitation("README")).toBeNull();
  });
});
