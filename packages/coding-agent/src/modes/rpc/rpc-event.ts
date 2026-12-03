import { isDeepStrictEqual } from "node:util";
import type { AgentSessionEvent } from "../../core/agent-session.ts";
import { toJsonEvent } from "../json-event.ts";

const MIN_REFERENCE_CHARS = 4096;

function snapshotContent(content: unknown) {
	if (!Array.isArray(content)) return;
	let size = 0;
	for (const block of content) {
		const value = block?.type === "text" ? block.text : block?.type === "image" ? block.data : undefined;
		if (typeof value !== "string") return;
		size += value.length;
	}
	if (size < MIN_REFERENCE_CHARS) return;
	if (content.some((block) => Object.values(block).some((value) => typeof value !== "string" && value !== undefined)))
		return;
	return { source: content, snapshot: content.map((block) => ({ ...block })) };
}

export function createRpcEventProjector(compactEvents: boolean, toolResultRefs: boolean) {
	const results = new Map<
		string,
		NonNullable<ReturnType<typeof snapshotContent>> & { toolName: string; isError: boolean }
	>();
	return (event: AgentSessionEvent) => {
		if (toolResultRefs) {
			switch (event.type) {
				case "turn_start":
				case "turn_end":
				case "agent_end":
				case "agent_settled":
					results.clear();
					break;
				case "tool_execution_end": {
					const content = snapshotContent(event.result?.content);
					if (content)
						results.set(event.toolCallId, { ...content, toolName: event.toolName, isError: event.isError });
					else results.delete(event.toolCallId);
					break;
				}
				case "message_start":
				case "message_end": {
					const message = event.message;
					if (message.role !== "toolResult") break;
					const sent = results.get(message.toolCallId);
					if (event.type === "message_end") results.delete(message.toolCallId);
					if (
						sent &&
						sent.toolName === message.toolName &&
						sent.isError === message.isError &&
						sent.source === message.content &&
						isDeepStrictEqual(sent.snapshot, message.content)
					) {
						const { content: _content, ...metadata } = message;
						return { ...event, message: { ...metadata, contentFrom: "tool_execution_end" } };
					}
					break;
				}
			}
		}
		if (compactEvents && event.type === "turn_end") return { type: event.type };
		if (compactEvents && event.type === "agent_end") return { type: event.type, willRetry: event.willRetry };
		return toJsonEvent(event);
	};
}
