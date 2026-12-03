import type { ToolResultMessage } from "@earendil-works/pi-ai";
import { describe, expect, it } from "vitest";
import { createRpcEventProjector } from "../src/modes/rpc/rpc-event.ts";

function fixture(id: string, size = 4096) {
	const message: ToolResultMessage = {
		role: "toolResult",
		toolCallId: id,
		toolName: "fixture",
		content: [
			{ type: "text", text: "t".repeat(size) },
			{ type: "image", data: "abcd", mimeType: "image/png" },
		],
		details: { cancelled: true },
		isError: true,
		durationMs: 42,
		timestamp: 10,
	};
	const done = {
		type: "tool_execution_end",
		toolCallId: id,
		toolName: message.toolName,
		result: { content: message.content },
		isError: true,
	} as const;
	return { message, done, start: { type: "message_start", message }, end: { type: "message_end", message } } as const;
}

describe("RPC tool result references", () => {
	it.each([false, true])("preserves full messages without opt-in (compact=%s)", (compact) => {
		const project = createRpcEventProjector(compact, false);
		const f = fixture("a");
		for (const event of [f.done, f.start, f.end]) expect(project(event)).toBe(event);
	});

	it("matches parallel completions by call and preserves metadata and in-process messages", () => {
		const project = createRpcEventProjector(true, true);
		const items = [fixture("a"), fixture("b")];
		for (const f of [...items].reverse()) expect(project(f.done)).toBe(f.done);
		for (const f of items) {
			const { content, ...metadata } = f.message;
			for (const event of [f.start, f.end]) {
				expect(project(event)).toEqual({
					type: event.type,
					message: { ...metadata, contentFrom: "tool_execution_end" },
				});
				expect(event.message.content).toBe(content);
			}
			expect(project(f.end)).toBe(f.end);
		}
	});

	it("keeps changed, unpaired, small and cross-turn content intact", () => {
		const project = createRpcEventProjector(true, true);
		const f = fixture("a");
		expect(project(f.start)).toBe(f.start);
		project(f.done);
		project(f.start);
		const image = f.message.content[1];
		if (image.type === "image") image.mimeType = "image/jpeg";
		expect(project(f.end)).toBe(f.end);
		project(f.done);
		project({ type: "turn_start" });
		expect(project(f.end)).toBe(f.end);
		project(f.done);
		f.message.content = [...f.message.content];
		expect(project(f.end)).toBe(f.end);
		const small = fixture("a", 8);
		project(small.done);
		expect(project(small.end)).toBe(small.end);
	});
});
