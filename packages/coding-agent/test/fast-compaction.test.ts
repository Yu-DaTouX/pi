import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentMessage, StreamFn } from "@earendil-works/pi-agent-core";
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";
import type { AssistantMessage, Model, SimpleStreamOptions, Usage } from "@earendil-works/pi-ai/compat";
import { afterEach, describe, expect, it } from "vitest";
import {
	appendFastSummaryInstruction,
	computeAppendixBudgets,
	effectiveCompactionThreshold,
	estimateFixedPayloadTokens,
	fastCompact,
	formatUserMessagesBlock,
	prepareCompaction,
	selectReinjectFiles,
	shouldCompact,
} from "../src/core/compaction/index.ts";
import type { SessionEntry } from "../src/core/session-manager.ts";
import { SettingsManager } from "../src/core/settings-manager.ts";

const tempDirs: string[] = [];

afterEach(() => {
	for (const dir of tempDirs.splice(0)) {
		rmSync(dir, { recursive: true, force: true });
	}
});

function makeUsage(input: number, output = 100): Usage {
	return {
		input,
		output,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: input + output,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function makeModel(api: string, overrides: Partial<Model<any>> = {}): Model<any> {
	return {
		id: "test-model",
		name: "Test Model",
		api,
		provider: "test",
		baseUrl: "https://example.invalid",
		reasoning: true,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 200_000,
		maxTokens: 16_384,
		...overrides,
	};
}

function streamResult(message: AssistantMessage) {
	const stream = createAssistantMessageEventStream();
	queueMicrotask(() => {
		stream.push({ type: "done", reason: message.stopReason as "stop" | "length" | "toolUse", message });
		stream.end();
	});
	return stream;
}

describe("native compaction threshold & runtime overrides", () => {
	it("respects maxTokens and windowRatio while keeping classic defaults unchanged", () => {
		const classic = { enabled: true, reserveTokens: 16_384, keepRecentTokens: 20_000 };
		expect(effectiveCompactionThreshold(1_000_000, classic)).toBe(983_616);
		expect(shouldCompact(500_000, 1_000_000, classic)).toBe(false);

		const capped = { ...classic, maxTokens: 400_000, windowRatio: 0.9 };
		expect(effectiveCompactionThreshold(1_000_000, capped)).toBe(400_000);
		expect(shouldCompact(400_001, 1_000_000, capped)).toBe(true);
		expect(effectiveCompactionThreshold(200_000, capped)).toBe(180_000);
		expect(shouldCompact(180_001, 200_000, capped)).toBe(true);
	});

	it("keeps runtime compaction overrides in memory across reload without writing disk", async () => {
		const dir = mkdtempSync(join(tmpdir(), "pi-fast-compact-settings-"));
		tempDirs.push(dir);
		const sm = SettingsManager.create(dir, dir);
		sm.setRuntimeCompactionOverrides({
			strategy: "fast",
			maxTokens: 300_000,
			windowRatio: 0.9,
			reinjectFiles: false,
		});
		expect(sm.getCompactionSettings()).toMatchObject({
			enabled: true,
			strategy: "fast",
			maxTokens: 300_000,
			windowRatio: 0.9,
			reinjectFiles: false,
		});
		await sm.reload();
		expect(sm.getCompactionSettings()).toMatchObject({
			strategy: "fast",
			maxTokens: 300_000,
			windowRatio: 0.9,
			reinjectFiles: false,
		});
		sm.setRuntimeCompactionOverrides({ maxTokens: null });
		expect(sm.getCompactionSettings().maxTokens).toBeUndefined();
	});
});

describe("fast compaction helpers", () => {
	it("appends summary instructions for Google Gemini and Vertex payloads without stripping tools", () => {
		const geminiPayload = {
			model: "gemini-2.5-pro",
			contents: [
				{ role: "user", parts: [{ text: "hello" }] },
				{ role: "model", parts: [{ text: "hi" }] },
			],
			config: {
				systemInstruction: "Be helpful",
				tools: [{ functionDeclarations: [{ name: "read" }] }],
			},
		};
		const next = appendFastSummaryInstruction("google-generative-ai", geminiPayload, "Summarize now", 9_000);
		expect(next).not.toBeNull();
		const contents = next?.contents as Array<{ role: string; parts: Array<{ text: string }> }>;
		expect(contents).toHaveLength(3);
		expect(contents[2]).toEqual({ role: "user", parts: [{ text: "Summarize now" }] });
		const config = next?.config as Record<string, unknown>;
		expect(config.maxOutputTokens).toBe(9_000);
		expect(config.systemInstruction).toBe("Be helpful");
		expect(config.tools).toEqual(geminiPayload.config.tools);
		expect(config.toolConfig).toBeUndefined();

		const vertexPayload = {
			model: "gemini-2.5-pro",
			contents: [{ role: "user", parts: [{ text: "hello" }] }],
			config: {},
		};
		const merged = appendFastSummaryInstruction("google-vertex", vertexPayload, "Summarize", 8_000);
		const mergedContents = merged?.contents as Array<{ role: string; parts: Array<{ text: string }> }>;
		expect(mergedContents).toHaveLength(1);
		expect(mergedContents[0].parts).toEqual([{ text: "hello" }, { text: "Summarize" }]);
	});

	it("keeps tool selection unchanged so the cached prefix still matches", () => {
		const tools = [{ type: "function", function: { name: "read" } }];
		const completions = appendFastSummaryInstruction(
			"openai-completions",
			{ model: "m", messages: [{ role: "user", content: "hi" }], tools, max_tokens: 1000 },
			"Summarize",
			9_000,
		);
		expect(completions).not.toHaveProperty("tool_choice");
		expect(completions?.tools).toBe(tools);
		expect(completions?.max_tokens).toBe(9_000);

		const anthropic = appendFastSummaryInstruction(
			"anthropic-messages",
			{ model: "m", messages: [{ role: "user", content: "hi" }], tools, tool_choice: { type: "auto" } },
			"Summarize",
			9_000,
		);
		expect(anthropic?.tool_choice).toEqual({ type: "auto" });

		const responses = appendFastSummaryInstruction(
			"openai-responses",
			{ model: "m", input: [], tools },
			"Summarize",
			9_000,
		);
		expect(responses).not.toHaveProperty("tool_choice");
	});

	it("prioritizes modified files over read-only files for re-injection", () => {
		const summarized: AgentMessage[] = [
			{
				role: "assistant",
				api: "anthropic-messages",
				provider: "test",
				model: "m",
				stopReason: "toolUse",
				timestamp: 1,
				usage: makeUsage(100),
				content: [
					{ type: "toolCall", id: "c1", name: "edit", arguments: { path: "src/core.ts" } },
					{ type: "toolCall", id: "c2", name: "read", arguments: { path: "src/ref1.ts" } },
					{ type: "toolCall", id: "c3", name: "read", arguments: { path: "src/ref2.ts" } },
					{ type: "toolCall", id: "c4", name: "read", arguments: { path: "src/ref3.ts" } },
					{ type: "toolCall", id: "c5", name: "read", arguments: { path: "src/ref4.ts" } },
					{ type: "toolCall", id: "c6", name: "read", arguments: { path: "src/ref5.ts" } },
				],
			},
			...["c1", "c2", "c3", "c4", "c5", "c6"].map(
				(id, i): AgentMessage => ({
					role: "toolResult",
					toolCallId: id,
					toolName: id === "c1" ? "edit" : "read",
					content: [{ type: "text", text: "ok" }],
					isError: false,
					timestamp: 2 + i,
				}),
			),
		];
		const picked = selectReinjectFiles(summarized, [], 5);
		expect(picked[0]).toBe("src/core.ts");
		expect(picked).toHaveLength(5);
	});

	it("keeps both head and tail when a single user message exceeds budget", () => {
		const longMsg = `${"HEAD_MARKER ".repeat(30)}${"x".repeat(400)} FINAL_USER_INSTRUCTION`;
		const block = formatUserMessagesBlock(undefined, [{ role: "user", content: longMsg, timestamp: 1 }], 1, 160);
		expect(block).toContain("HEAD_MARKER");
		expect(block).toContain("FINAL_USER_INSTRUCTION");
		expect(block).toContain("[...]");
	});

	it("estimates fixed overhead from provider payload and scales appendix budgets", () => {
		const payload = {
			system: "a".repeat(8000),
			tools: [{ name: "bash", description: "b".repeat(8000) }],
		};
		const fixed = estimateFixedPayloadTokens(payload);
		expect(fixed).toBeGreaterThan(3500);
		const budgets = computeAppendixBudgets({
			window: 200_000,
			summaryTokens: 4_000,
			keptTokens: 20_000,
			fixedTokens: fixed,
		});
		expect(budgets.userTokens).toBeGreaterThan(0);
		expect(budgets.fileTokens).toBeGreaterThan(0);
	});

	it("calibrates cut point with measured usage scale under fast strategy", () => {
		const entries: SessionEntry[] = [];
		let parentId: string | null = null;
		for (let i = 0; i < 6; i++) {
			const uId = `u${i}`;
			entries.push({
				type: "message",
				id: uId,
				parentId,
				timestamp: new Date(1000 + i * 20).toISOString(),
				message: { role: "user", content: "中".repeat(2000), timestamp: 1000 + i * 20 },
			});
			parentId = uId;
			const aId = `a${i}`;
			entries.push({
				type: "message",
				id: aId,
				parentId,
				timestamp: new Date(1010 + i * 20).toISOString(),
				message: {
					role: "assistant",
					api: "anthropic-messages",
					provider: "test",
					model: "m",
					stopReason: "stop",
					content: [{ type: "text", text: "文".repeat(2000) }],
					usage: makeUsage(40_000),
					timestamp: 1010 + i * 20,
				},
			});
			parentId = aId;
		}
		const classicPrep = prepareCompaction(entries, {
			enabled: true,
			reserveTokens: 16_384,
			keepRecentTokens: 4_000,
			strategy: "classic",
		});
		const fastPrep = prepareCompaction(entries, {
			enabled: true,
			reserveTokens: 16_384,
			keepRecentTokens: 4_000,
			strategy: "fast",
		});
		expect(classicPrep).toBeDefined();
		expect(fastPrep).toBeDefined();
		expect(fastPrep!.tokenScale).toBeGreaterThan(2);
		expect(fastPrep!.messagesToSummarize.length).toBeGreaterThan(classicPrep!.messagesToSummarize.length);

		const lowUsageEntries: SessionEntry[] = entries.map((entry) =>
			entry.type === "message" && entry.message.role === "assistant"
				? { ...entry, message: { ...entry.message, usage: makeUsage(50) } }
				: entry,
		);
		const lowUsageClassic = prepareCompaction(lowUsageEntries, {
			enabled: true,
			reserveTokens: 16_384,
			keepRecentTokens: 4_000,
			strategy: "classic",
		});
		const lowUsageFast = prepareCompaction(lowUsageEntries, {
			enabled: true,
			reserveTokens: 16_384,
			keepRecentTokens: 4_000,
			strategy: "fast",
		});
		expect(lowUsageFast).toBeDefined();
		expect(lowUsageFast!.tokenScale).toBeUndefined();
		expect(lowUsageFast!.messagesToSummarize.length).toBe(lowUsageClassic!.messagesToSummarize.length);
	});
});

describe("fastCompact execution", () => {
	it("retries once in-place on prefix length truncation, runs file reinject and snapshot in parallel", async () => {
		const dir = mkdtempSync(join(tmpdir(), "pi-fast-compact-run-"));
		tempDirs.push(dir);
		writeFileSync(join(dir, "app.ts"), "export const answer = 42;\n", "utf8");
		const sessionFile = join(dir, "session.jsonl");

		const u1: AgentMessage = { role: "user", content: "请把 app.ts 里的 answer 改成 42 并验证", timestamp: 1000 };
		const a1: AgentMessage = {
			role: "assistant",
			api: "google-generative-ai",
			provider: "test",
			model: "test-model",
			stopReason: "toolUse",
			timestamp: 1010,
			usage: makeUsage(10_000),
			content: [
				{ type: "text", text: "正在修改" },
				{ type: "toolCall", id: "t1", name: "edit", arguments: { path: "app.ts" } },
			],
		};
		const r1: AgentMessage = {
			role: "toolResult",
			toolCallId: "t1",
			toolName: "edit",
			isError: false,
			timestamp: 1020,
			content: [{ type: "text", text: `edited app.ts\n${"detail ".repeat(300)}` }],
		};
		const a2: AgentMessage = {
			role: "assistant",
			api: "google-generative-ai",
			provider: "test",
			model: "test-model",
			stopReason: "stop",
			timestamp: 1030,
			usage: makeUsage(12_000),
			content: [{ type: "text", text: "已完成修改并验证通过。" }],
		};
		const branchEntries: SessionEntry[] = [
			{ type: "message", id: "e1", parentId: null, timestamp: new Date(1000).toISOString(), message: u1 },
			{ type: "message", id: "e2", parentId: "e1", timestamp: new Date(1010).toISOString(), message: a1 },
			{ type: "message", id: "e3", parentId: "e2", timestamp: new Date(1020).toISOString(), message: r1 },
			{ type: "message", id: "e4", parentId: "e3", timestamp: new Date(1030).toISOString(), message: a2 },
		];

		let callCount = 0;
		const seenPayloads: unknown[] = [];
		const streamFn: StreamFn = async (model, _ctx, options) => {
			callCount++;
			const opts = options as SimpleStreamOptions | undefined;
			const injected = await opts?.onPayload?.({}, model);
			seenPayloads.push(injected);
			if (callCount === 1) {
				return streamResult({
					role: "assistant",
					api: model.api,
					provider: model.provider,
					model: model.id,
					stopReason: "length",
					content: [{ type: "text", text: "partial..." }],
					usage: makeUsage(12_000, 500),
					timestamp: Date.now(),
				});
			}
			return streamResult({
				role: "assistant",
				api: model.api,
				provider: model.provider,
				model: model.id,
				stopReason: "stop",
				content: [
					{ type: "text", text: "## Goal\n修改 app.ts 并验证\n\n## Progress\n### Done\n- [x] 更新 answer=42" },
				],
				usage: makeUsage(12_000, 120),
				timestamp: Date.now(),
			});
		};

		const result = await fastCompact({
			preparation: {
				firstKeptEntryId: "e4",
				messagesToSummarize: [u1, a1, r1],
				turnPrefixMessages: [],
				isSplitTurn: false,
				tokensBefore: 12_000,
				fileOps: { read: new Set(), written: new Set(), edited: new Set(["app.ts"]) },
				settings: {
					enabled: true,
					reserveTokens: 16_384,
					keepRecentTokens: 20_000,
					strategy: "fast",
					reinjectFiles: true,
					historySnapshot: true,
				},
			},
			branchEntries,
			model: makeModel("google-generative-ai"),
			thinkingLevel: "high",
			streamFn,
			sessionId: "sess-1",
			sessionFile,
			cwd: dir,
			reason: "threshold",
			lastRequest: {
				payload: {
					model: "test-model",
					contents: [{ role: "user", parts: [{ text: "history" }] }],
					config: { systemInstruction: "sys" },
				},
				provider: "test",
				modelId: "test-model",
				api: "google-generative-ai",
				mark: { role: "toolResult", timestamp: 1020, toolCallId: "t1" },
				fixedTokens: 2_000,
			},
		});

		expect(callCount).toBe(2);
		expect(result.details?.path).toBe("prefix");
		expect(result.details?.lengthRetries).toBe(1);
		expect(seenPayloads[1]).toBeTruthy();
		expect(result.summary).toContain("<current-files>");
		expect(result.summary).toContain("export const answer = 42;");
		expect(result.summary).toContain("<history-snapshot>");
		expect(result.summary).toContain("<user-messages>");
		expect(readFileSync(`${sessionFile}.history.txt`, "utf8")).toContain("### [#1.3 tool_result edit call=t1 ok]");
	});

	it("throttles reasoning to low on cold chunked fallback", async () => {
		const dir = mkdtempSync(join(tmpdir(), "pi-fast-compact-cold-"));
		tempDirs.push(dir);
		const u1: AgentMessage = { role: "user", content: "summarize this long log", timestamp: 1000 };
		const r1: AgentMessage = {
			role: "toolResult",
			toolCallId: "t1",
			toolName: "bash",
			isError: false,
			timestamp: 1010,
			content: [{ type: "text", text: "log line\n".repeat(400) }],
		};
		const observedReasoning: Array<string | undefined> = [];
		const streamFn: StreamFn = async (model, _ctx, options) => {
			observedReasoning.push((options as SimpleStreamOptions | undefined)?.reasoning);
			return streamResult({
				role: "assistant",
				api: model.api,
				provider: model.provider,
				model: model.id,
				stopReason: "stop",
				content: [{ type: "text", text: "## Goal\nDone" }],
				usage: makeUsage(4_000, 50),
				timestamp: Date.now(),
			});
		};

		const result = await fastCompact({
			preparation: {
				firstKeptEntryId: "e2",
				messagesToSummarize: [u1, r1],
				turnPrefixMessages: [],
				isSplitTurn: false,
				tokensBefore: 10_000,
				fileOps: { read: new Set(), written: new Set(), edited: new Set() },
				settings: {
					enabled: true,
					reserveTokens: 16_384,
					keepRecentTokens: 20_000,
					strategy: "fast",
					reinjectFiles: false,
					historySnapshot: false,
				},
			},
			branchEntries: [],
			model: makeModel("anthropic-messages"),
			thinkingLevel: "xhigh",
			streamFn,
			cwd: dir,
			reason: "overflow",
		});

		expect(result.details?.path).toBe("chunked");
		expect(observedReasoning).toEqual(["low"]);
	});
});
