import { describe, expect, it } from "vitest";
import { NdjsonParser, readNdjson } from "./ndjson";

describe("NdjsonParser", () => {
  it("handles objects split across fragments", () => {
    const parser = new NdjsonParser();
    expect(parser.push('{"a":1}\n{"b"')).toEqual([{ a: 1 }]);
    expect(parser.push(':2}\n\n{"c":3}')).toEqual([{ b: 2 }]);
    expect(parser.flush()).toEqual([{ c: 3 }]);
    expect(parser.flush()).toEqual([]);
  });
});

describe("readNdjson", () => {
  it("reads a byte stream including multi-byte characters split across chunks", async () => {
    const bytes = new TextEncoder().encode('{"type":"token","text":"héllo ✓"}\n{"type":"done"}\n');
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        // Split in the middle of the multi-byte "é".
        controller.enqueue(bytes.slice(0, 27));
        controller.enqueue(bytes.slice(27));
        controller.close();
      },
    });
    const events = [];
    for await (const event of readNdjson(stream)) events.push(event);
    expect(events).toEqual([{ type: "token", text: "héllo ✓" }, { type: "done" }]);
  });
});
