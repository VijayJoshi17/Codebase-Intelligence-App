/**
 * Incrementally parses a newline-delimited JSON stream.
 * Feed it arbitrary text fragments; it returns every complete object seen so far.
 */
export class NdjsonParser<T = unknown> {
  private buffer = "";

  push(fragment: string): T[] {
    this.buffer += fragment;
    const lines = this.buffer.split("\n");
    this.buffer = lines.pop() ?? "";
    return lines.filter((line) => line.trim()).map((line) => JSON.parse(line) as T);
  }

  flush(): T[] {
    const rest = this.buffer.trim();
    this.buffer = "";
    return rest ? [JSON.parse(rest) as T] : [];
  }
}

export async function* readNdjson<T>(body: ReadableStream<Uint8Array>): AsyncGenerator<T> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  const parser = new NdjsonParser<T>();
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      yield* parser.push(decoder.decode(value, { stream: true }));
    }
    yield* parser.push(decoder.decode());
    yield* parser.flush();
  } finally {
    reader.releaseLock();
  }
}
