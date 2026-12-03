export type SseEvent = { event: string; data: unknown };

/**
 * Incremental parser for a text/event-stream body.
 * Feed it decoded text as it arrives; it returns the events completed so far
 * and keeps any partial event buffered for the next call.
 */
export function createSseParser() {
  let buffer = "";

  return function push(text: string): SseEvent[] {
    buffer += text.replace(/\r\n/g, "\n");
    const events: SseEvent[] = [];
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf("\n\n");

      let event = "message";
      const dataLines: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
      }
      if (dataLines.length === 0) continue;
      try {
        events.push({ event, data: JSON.parse(dataLines.join("\n")) });
      } catch {
        // Ignore malformed events rather than killing the stream.
      }
    }
    return events;
  };
}
