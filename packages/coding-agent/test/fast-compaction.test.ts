import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentMessage, StreamFn } from "@earendil-works/pi-agent-core";
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";
import type { AssistantMessage, Model, SimpleStreamOptions, Usage } from "@earendil-works/pi-ai/compat";
import { afterEach, describe, expect, it } from "vitest";
import {
	appendFastSummaryInstruction,
	classifyHostMessage,
	computeAppendixBudgets,
	effectiveCompactionThreshold,
	estimateFixedPayloadTokens,
	fastCompact,
	finalizeSpeculativeCompaction,
	formatUserMessagesBlock,
	precomputeFastSummary,
	prepareCompaction,
	selectReinjectFiles,
	shouldCompact,
	shouldPrecompact,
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

	it("classifies host-injected messages and leaves user text alone", () => {
		expect(classifyHostMessage('<subagent-notification id="s1" status="done">\nok\n</subagent-notification>')).toBe(
			"subagent-notice",
		);
		expect(classifyHostMessage('<session-message id="m1" kind="message">\nhi\n</session-message>')).toBe(
			"session-message",
		);
		expect(classifyHostMessage("[额度换号 · 自动继续 1/1]\n中断")).toBe("continuation");
		expect(classifyHostMessage("[Auto-continue 1/1] retry")).toBe("continuation");
		expect(classifyHostMessage("额度已恢复，请从上一轮中断的地方继续完成任务。")).toBe("quota-resume");
		expect(classifyHostMessage("[砚宿主通知：后台终端命令]")).toBe("host-notice");
		expect(classifyHostMessage("【宿主提示】到点。不要再调用任何工具，立刻用已有的资料交出结论")).toBe("host-notice");
		expect(classifyHostMessage("【主会话追加】继续排查")).toBe("parent-followup");
		expect(classifyHostMessage("<fork-directive>\ntask\n</fork-directive>")).toBe("fork-directive");
		expect(classifyHostMessage("<side-question>\nwhy?\n</side-question>")).toBe("side-question");
		expect(classifyHostMessage("请解释 <subagent-notification> 这个标签")).toBeNull();
	});

	it("keeps only the user's own words in <user-messages> and labels other-session messages", () => {
		const block = formatUserMessagesBlock(
			undefined,
			[
				{ role: "user", content: "只改 src，不要推送", timestamp: 1 },
				{
					role: "user",
					content:
						'<subagent-notification id="s1" status="done">\n<user-messages>\nSUBAGENT_CLAIM\n</user-messages>\n</subagent-notification>',
					timestamp: 2,
				},
				{ role: "user", content: "【主会话追加】PARENT_FOLLOWUP", timestamp: 3 },
				{ role: "user", content: "[额度换号 · 自动继续 1/1]\nCONTINUATION", timestamp: 4 },
			],
			1,
			20_000,
		);
		const userParts = [...block.matchAll(/<user-messages>([\s\S]*?)<\/user-messages>/g)].map((m) => m[1]).join("\n");
		expect(userParts).toContain("不要推送");
		expect(userParts).not.toMatch(/SUBAGENT_CLAIM|PARENT_FOLLOWUP|CONTINUATION/);
		const other = block.match(/<other-session-messages>[\s\S]*<\/other-session-messages>/)?.[0] ?? "";
		expect(other).toContain("SUBAGENT_CLAIM");
		expect(other).toContain("PARENT_FOLLOWUP");
		expect(other).not.toContain("CONTINUATION");

		const next = formatUserMessagesBlock(
			`## Goal\nx${block}`,
			[{ role: "user", content: "第二轮", timestamp: 5 }],
			2,
			20_000,
		);
		expect(next).toContain("[#1.1] 只改 src");
		expect(next).toContain("[#2.1] 第二轮");
		expect(next.match(/<other-session-messages>[\s\S]*<\/other-session-messages>/)?.[0]).toContain("PARENT_FOLLOWUP");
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

	it("guides compact summary length under ~1200 tokens and triggers precompact at 80%", () => {
		const fastSettings = {
			enabled: true,
			reserveTokens: 16_384,
			keepRecentTokens: 20_000,
			maxTokens: 400_000,
			windowRatio: 0.9,
			strategy: "fast" as const,
		};
		expect(shouldPrecompact(319_999, 1_000_000, fastSettings)).toBe(false);
		expect(shouldPrecompact(320_000, 1_000_000, fastSettings)).toBe(true);
		expect(shouldPrecompact(400_000, 1_000_000, fastSettings)).toBe(true);
		expect(shouldPrecompact(400_001, 1_000_000, fastSettings)).toBe(false);
		expect(shouldPrecompact(350_000, 1_000_000, { ...fastSettings, precompact: false })).toBe(false);
		expect(shouldPrecompact(350_000, 1_000_000, { ...fastSettings, strategy: "classic" })).toBe(false);
	});

	it("precomputes a prefix summary at anchor and commits post-anchor turns verbatim without loss", async () => {
		const dir = mkdtempSync(join(tmpdir(), "pi-speculative-compact-"));
		tempDirs.push(dir);
		const targetFile = join(dir, "config.mjs");
		writeFileSync(targetFile, "export const LIMIT = 2;\n", "utf8");
		const sessionFile = join(dir, "session.jsonl");

		const u1: AgentMessage = { role: "user", content: "Read config.mjs and audit shards", timestamp: 1000 };
		const a1: AgentMessage = {
			role: "assistant",
			api: "openai-completions",
			provider: "test",
			model: "test-model",
			stopReason: "toolUse",
			content: [{ type: "toolCall", id: "c1", name: "edit", arguments: { path: "config.mjs" } }],
			usage: makeUsage(320_000, 100),
			timestamp: 1001,
		};
		const t1: AgentMessage = {
			role: "toolResult",
			toolCallId: "c1",
			toolName: "edit",
			isError: false,
			timestamp: 1002,
			content: [{ type: "text", text: "updated config.mjs ".repeat(400) }],
		};
		const a2: AgentMessage = {
			role: "assistant",
			api: "openai-completions",
			provider: "test",
			model: "test-model",
			stopReason: "stop",
			content: [{ type: "text", text: "Done updating config.mjs" }],
			usage: makeUsage(325_000, 80),
			timestamp: 1003,
		};
		const anchorBranch: SessionEntry[] = [
			{ type: "message", id: "e1", parentId: null, timestamp: "2026-12-14T00:00:00Z", message: u1 },
			{ type: "message", id: "e2", parentId: "e1", timestamp: "2026-12-14T00:00:01Z", message: a1 },
			{ type: "message", id: "e3", parentId: "e2", timestamp: "2026-12-14T00:00:02Z", message: t1 },
			{ type: "message", id: "e4", parentId: "e3", timestamp: "2026-12-14T00:00:03Z", message: a2 },
		];

		const model = makeModel("openai-completions", { contextWindow: 1_000_000, maxTokens: 64_000 });
		const settings = {
			enabled: true,
			reserveTokens: 16_384,
			keepRecentTokens: 500,
			maxTokens: 400_000,
			windowRatio: 0.9,
			strategy: "fast" as const,
		};

		let capturedInstruction = "";
		const streamFn: StreamFn = async (m, _ctx, options) => {
			const payload = (options as SimpleStreamOptions | undefined)?.onPayload?.({}, m) as {
				messages?: Array<{ content?: string }>;
			};
			capturedInstruction = payload?.messages?.at(-1)?.content ?? "";
			return streamResult({
				role: "assistant",
				api: m.api,
				provider: m.provider,
				model: m.id,
				stopReason: "stop",
				content: [{ type: "text", text: "## Goal\nAudit shards\n## Progress\n### Done\n- [x] Edited config.mjs" }],
				usage: makeUsage(325_500, 120),
				timestamp: Date.now(),
			});
		};

		const artifact = await precomputeFastSummary({
			branchEntries: anchorBranch,
			settings,
			tokensAtAnchor: 325_000,
			model,
			streamFn,
			cwd: dir,
			lastRequest: {
				provider: "test",
				modelId: "test-model",
				api: "openai-completions",
				payload: { model: "test-model", messages: [{ role: "user", content: "hi" }], max_tokens: 64_000 },
				mark: { role: "toolResult", timestamp: 1002, toolCallId: "c1" },
				fixedTokens: 4_000,
			},
		});

		expect(artifact).not.toBeNull();
		// Anchored at the last message the provider already cached; its response stays verbatim.
		expect(artifact?.anchorEntryId).toBe("e3");
		expect(artifact?.tokensAtAnchor).toBe(325_000);
		expect(capturedInstruction).toContain("under about 1200 tokens");
		expect(capturedInstruction).not.toContain("<recent-messages>");

		// Simulate disk edit and a brand-new post-anchor turn that pushes context past 400K.
		writeFileSync(targetFile, "export const LIMIT = 5;\n", "utf8");
		const u2: AgentMessage = { role: "user", content: "New turn after precompaction: keep LIMIT=5", timestamp: 2000 };
		const a3: AgentMessage = {
			role: "assistant",
			api: "openai-completions",
			provider: "test",
			model: "test-model",
			stopReason: "stop",
			content: [{ type: "text", text: "Acknowledged LIMIT=5" }],
			usage: makeUsage(410_000, 40),
			timestamp: 2001,
		};
		const extendedBranch: SessionEntry[] = [
			...anchorBranch,
			{ type: "message", id: "e5", parentId: "e4", timestamp: "2026-12-14T00:01:00Z", message: u2 },
			{ type: "message", id: "e6", parentId: "e5", timestamp: "2026-12-14T00:01:01Z", message: a3 },
		];
		const prep = prepareCompaction(extendedBranch, settings)!;
		expect(prep).toBeDefined();

		const committed = await finalizeSpeculativeCompaction({
			artifact: artifact!,
			preparation: prep,
			branchEntries: extendedBranch,
			model,
			cwd: dir,
			sessionFile,
		});

		expect(committed).not.toBeNull();
		expect(committed?.firstKeptEntryId).toBe("e4");
		expect(committed?.details?.precompacted).toBe(true);
		expect(committed?.details?.path).toBe("prefix");
		expect(committed?.summary).toContain("export const LIMIT = 5;");
		expect(committed?.summary).toContain("<history-snapshot>");
		expect(readFileSync(`${sessionFile}.history.txt`, "utf8")).toContain("updated config.mjs");

		// Invariant 1: anchor missing after branch switch -> null (safe fallback)
		const diverged = extendedBranch.filter((e) => e.id !== "e3");
		expect(
			await finalizeSpeculativeCompaction({
				artifact: artifact!,
				preparation: prep,
				branchEntries: diverged,
				model,
				cwd: dir,
			}),
		).toBeNull();

		// Invariant 2: context_edit after anchor -> null (safe fallback)
		const withEdit: SessionEntry[] = [
			...anchorBranch,
			{
				type: "context_edit",
				id: "ce1",
				parentId: "e4",
				timestamp: "2026-12-14T00:00:30Z",
				targetId: "e3",
				replacement: null,
			},
			{ type: "message", id: "e5", parentId: "ce1", timestamp: "2026-12-14T00:01:00Z", message: u2 },
		];
		expect(
			await finalizeSpeculativeCompaction({
				artifact: artifact!,
				preparation: prep,
				branchEntries: withEdit,
				model,
				cwd: dir,
			}),
		).toBeNull();

		// Invariant 3: first post-anchor entry is toolResult (not turn start) -> null (safe fallback)
		const midTurnBranch: SessionEntry[] = [
			...anchorBranch.slice(0, 3),
			{
				type: "message",
				id: "e5-tr",
				parentId: "e3",
				timestamp: "2026-12-14T00:01:00Z",
				message: {
					role: "toolResult",
					toolCallId: "orphan",
					toolName: "read",
					isError: false,
					timestamp: 2000,
					content: [{ type: "text", text: "orphan" }],
				},
			},
		];
		expect(
			await finalizeSpeculativeCompaction({
				artifact: artifact!,
				preparation: prep,
				branchEntries: midTurnBranch,
				model,
				cwd: dir,
			}),
		).toBeNull();

		// Invariant 4: context_edit after lastRequest.mark invalidates precomputeFastSummary
		const baseLastRequest = {
			provider: "test",
			modelId: "test-model",
			api: "openai-completions",
			payload: { model: "test-model", messages: [{ role: "user", content: "hi" }], max_tokens: 64_000 },
			mark: { role: "toolResult", timestamp: 1002, toolCallId: "c1" },
			fixedTokens: 4_000,
		};
		const editedAfterMark: SessionEntry[] = [
			...anchorBranch,
			{
				type: "context_edit",
				id: "ce-mark",
				parentId: "e4",
				timestamp: "2026-12-14T00:00:25Z",
				targetId: "e3",
				replacement: null,
			},
		];
		expect(
			await precomputeFastSummary({
				branchEntries: editedAfterMark,
				settings,
				tokensAtAnchor: 325_000,
				model,
				streamFn,
				cwd: dir,
				lastRequest: baseLastRequest,
			}),
		).toBeNull();

		// Invariant 5: a custom_message after lastRequest.mark stays verbatim instead of being summarized
		capturedInstruction = "";
		const customAfterMark: SessionEntry = {
			type: "custom_message",
			id: "cm-after",
			parentId: "e4",
			timestamp: "2026-12-14T00:00:28Z",
			customType: "note",
			content: "CUSTOM_MARKER_AFTER_MARK",
			display: true,
		};
		const customArtifact = await precomputeFastSummary({
			branchEntries: [...anchorBranch, customAfterMark],
			settings,
			tokensAtAnchor: 325_000,
			model,
			streamFn,
			cwd: dir,
			lastRequest: baseLastRequest,
		});
		expect(customArtifact?.anchorEntryId).toBe("e3");
		expect(capturedInstruction).not.toContain("CUSTOM_MARKER_AFTER_MARK");

		// Invariant 6: a tool result cannot start the kept part, so the anchor moves to the branch end
		// and the unsent messages go into the summary request.
		const trailingResult: SessionEntry = {
			type: "message",
			id: "e4-tr",
			parentId: "e3",
			timestamp: "2026-12-14T00:00:03Z",
			message: { ...t1, toolCallId: "c2", timestamp: 1003, content: [{ type: "text", text: "UNSENT_TOOL_RESULT" }] },
		};
		const trailingArtifact = await precomputeFastSummary({
			branchEntries: [...anchorBranch.slice(0, 3), trailingResult],
			settings,
			tokensAtAnchor: 325_000,
			model,
			streamFn,
			cwd: dir,
			lastRequest: baseLastRequest,
		});
		expect(trailingArtifact?.anchorEntryId).toBe("e4-tr");
		expect(capturedInstruction).toContain("UNSENT_TOOL_RESULT");

		// Warming starts at 80% of the threshold, so a kept part of 35% (that 20% plus large tool results)
		// must still commit; 50% must not.
		const commitWithTail = (share: number) => {
			const chars = settings.maxTokens * share * 4;
			const longTail: SessionEntry = {
				type: "message",
				id: "e5-long",
				parentId: "e4",
				timestamp: "2026-12-14T00:01:00Z",
				message: { role: "user", content: "x".repeat(chars), timestamp: 2000 },
			};
			return finalizeSpeculativeCompaction({
				artifact: artifact!,
				preparation: { ...prep, tokenScale: 1 },
				branchEntries: [...anchorBranch, longTail],
				model,
				cwd: dir,
			});
		};
		expect(await commitWithTail(0.35)).not.toBeNull();
		expect(await commitWithTail(0.5)).toBeNull();

		// A request that was sent but gave no usable summary reports why, and what it cost.
		const precomputeAnswering = (answer: Partial<AssistantMessage>) =>
			precomputeFastSummary({
				branchEntries: anchorBranch,
				settings,
				tokensAtAnchor: 325_000,
				model,
				streamFn: async (m) =>
					streamResult({
						role: "assistant",
						api: m.api,
						provider: m.provider,
						model: m.id,
						stopReason: "stop",
						content: [],
						usage: makeUsage(1_000, 10),
						timestamp: Date.now(),
						...answer,
					}),
				cwd: dir,
				lastRequest: baseLastRequest,
			});
		await expect(
			precomputeAnswering({ content: [{ type: "text", text: "longer than its source ".repeat(2_000) }] }),
		).rejects.toMatchObject({ category: "grew", usage: { input: 1_000 } });
		await expect(precomputeAnswering({ stopReason: "error", errorMessage: "boom" })).rejects.toMatchObject({
			category: "error",
			message: "boom",
		});
		// Both attempts were paid for.
		await expect(precomputeAnswering({ stopReason: "length" })).rejects.toMatchObject({
			category: "length",
			usage: { input: 2_000 },
		});
	});
});
