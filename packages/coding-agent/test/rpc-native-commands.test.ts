import { existsSync, mkdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Agent } from "@earendil-works/pi-agent-core";
import { type AssistantMessage, createAssistantMessageEventStream, getModel } from "@earendil-works/pi-ai/compat";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AgentSession } from "../src/core/agent-session.ts";
import type { AgentSessionRuntime } from "../src/core/agent-session-runtime.ts";
import { AuthStorage } from "../src/core/auth-storage.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { SettingsManager } from "../src/core/settings-manager.ts";
import { runRpcMode } from "../src/modes/rpc/rpc-mode.ts";
import { createInMemoryModelRegistry, getModelRuntime } from "./model-runtime-test-utils.ts";
import { createTestExtensionsResult, createTestResourceLoader } from "./utilities.ts";

const rpcIo = vi.hoisted(() => ({
	outputLines: [] as string[],
	lineHandler: undefined as ((line: string) => void) | undefined,
}));

vi.mock("../src/core/output-guard.js", () => ({
	flushRawStdout: vi.fn(async () => {}),
	takeOverStdout: vi.fn(),
	waitForRawStdoutBackpressure: vi.fn(async () => {}),
	writeRawStdout: (line: string) => {
		rpcIo.outputLines.push(line);
	},
}));

vi.mock("../src/modes/interactive/theme/theme.js", () => ({ theme: {} }));

vi.mock("../src/modes/rpc/jsonl.js", () => ({
	attachJsonlLineReader: vi.fn((_stream: NodeJS.ReadableStream, onLine: (line: string) => void) => {
		rpcIo.lineHandler = onLine;
		return () => {};
	}),
	serializeJsonLine: (value: unknown) => `${JSON.stringify(value)}\n`,
}));

function makeAssistant(text: string): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		api: "anthropic-messages",
		provider: "anthropic",
		model: "claude-sonnet-4-6",
		usage: {
			input: 10,
			output: 5,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 15,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

function parseLines(): Array<Record<string, unknown>> {
	return rpcIo.outputLines
		.flatMap((chunk) => chunk.split("\n"))
		.filter((line) => line.trim().length > 0)
		.map((line) => JSON.parse(line) as Record<string, unknown>);
}

async function sendRpc(command: Record<string, unknown>): Promise<Record<string, unknown>> {
	const id = `cmd-${Math.random().toString(36).slice(2)}`;
	const payload = { ...command, id };
	rpcIo.lineHandler?.(JSON.stringify(payload));
	const deadline = Date.now() + 5000;
	while (Date.now() < deadline) {
		const hit = parseLines().find((item) => item.type === "response" && item.id === id);
		if (hit) return hit;
		await new Promise((resolve) => setTimeout(resolve, 10));
	}
	throw new Error(`Timed out waiting for RPC response to ${String(command.type)}`);
}

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
	vi.unstubAllEnvs();
	rpcIo.outputLines = [];
	rpcIo.lineHandler = undefined;
	for (const fn of cleanups.splice(0).reverse()) {
		await fn();
	}
});

async function startFixtureRpc(options?: {
	responseDelayMs?: number;
	compactEvents?: boolean;
	onStream?: (modelId: string, reasoning: string | undefined) => void;
}) {
	vi.stubEnv("PI_RPC_COMPACT_EVENTS", options?.compactEvents ? "1" : "0");
	const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
	const tempDir = join(tmpdir(), `pi-rpc-native-${Date.now()}-${Math.random().toString(36).slice(2)}`);
	mkdirSync(tempDir, { recursive: true });
	process.env.PI_CODING_AGENT_DIR = tempDir;

	const modelA = getModel("anthropic", "claude-sonnet-4-6");
	const modelB = getModel("anthropic", "claude-haiku-4-5");
	if (!modelA || !modelB) throw new Error("Expected built-in anthropic models");

	const agent = new Agent({
		getApiKey: () => "test-key",
		initialState: { model: modelA, systemPrompt: "Test", tools: [] },
		streamFn: (model, _context, streamOptions) => {
			options?.onStream?.(model.id, (streamOptions as { reasoning?: string } | undefined)?.reasoning);
			const stream = createAssistantMessageEventStream();
			queueMicrotask(() => {
				const finish = () => {
					stream.push({ type: "done", reason: "stop", message: makeAssistant(`reply-from-${model.id}`) });
				};
				if (options?.responseDelayMs) {
					setTimeout(finish, options.responseDelayMs);
				} else {
					finish();
				}
			});
			return stream;
		},
	});

	const sessionManager = SessionManager.inMemory(tempDir);
	const settingsManager = SettingsManager.create(tempDir, tempDir, { projectTrusted: false });
	const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
	await authStorage.modify("anthropic", async () => ({ type: "api_key", key: "test-key" }));
	const modelRegistry = await createInMemoryModelRegistry(authStorage);

	const extPath = join(tempDir, "sample-ext.js");
	const extensionsResult = await createTestExtensionsResult([{ path: extPath, factory: () => {} }], tempDir);

	const session = new AgentSession({
		agent,
		sessionManager,
		settingsManager,
		cwd: tempDir,
		modelRuntime: getModelRuntime(modelRegistry),
		resourceLoader: createTestResourceLoader({ extensionsResult }),
		scopedModels: [{ model: modelA, thinkingLevel: "medium" }],
	});

	const runtimeHost = {
		session,
		newSession: vi.fn(async () => ({ cancelled: true })),
		switchSession: vi.fn(async () => ({ cancelled: true })),
		fork: vi.fn(async () => ({ cancelled: true, selectedText: "" })),
		dispose: vi.fn(async () => {}),
		setRebindSession: vi.fn(),
		takeUnreportedDiagnostics: vi.fn(() => []),
	} as unknown as AgentSessionRuntime;

	void runRpcMode(runtimeHost);
	const deadline = Date.now() + 2000;
	while (!rpcIo.lineHandler && Date.now() < deadline) {
		await new Promise((resolve) => setTimeout(resolve, 10));
	}
	if (!rpcIo.lineHandler) throw new Error("RPC mode did not attach input reader");

	cleanups.push(async () => {
		session.dispose();
		if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
		else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
		if (existsSync(tempDir)) rmSync(tempDir, { recursive: true, force: true });
	});

	return { session, tempDir, extPath, modelA, modelB };
}

describe("native RPC session and host commands", () => {
	it("get_session_stats carries the system context breakdown before and after a prompt", async () => {
		const { session } = await startFixtureRpc();
		const before = await sendRpc({ type: "get_session_stats" });
		const sources = (before.data as { contextSources: { sections: Array<{ name: string; tokens: number }> } })
			.contextSources;
		expect(sources.sections.map((section) => section.name)).toContain("preamble");
		expect(sources.sections.every((section) => section.tokens > 0)).toBe(true);

		await session.prompt("hello");
		const after = await sendRpc({ type: "get_session_stats" });
		const data = after.data as { contextSources: unknown; totalMessages: number };
		expect(data.totalMessages).toBeGreaterThan(0);
		expect(data.contextSources).toEqual(session.getContextSources());
	});

	it("supports get_tree(slim), navigate_tree, set_label, reload, and get_package_resources", async () => {
		const { session, extPath } = await startFixtureRpc();
		const sm = session.sessionManager;
		const u1 = sm.appendMessage({
			role: "user",
			content: [
				{ type: "text", text: "A".repeat(4000) },
				{ type: "image", data: "B".repeat(8000), mimeType: "image/png" },
			],
			timestamp: 1000,
		});
		const a1 = sm.appendMessage(makeAssistant("reply-1"));
		const u2 = sm.appendMessage({ role: "user", content: "branch-2", timestamp: 2000 });
		expect(u2).toBeTruthy();

		const badSession = await sendRpc({ type: "get_tree", expectedSessionId: "wrong-id", slim: true });
		expect(badSession.success).toBe(false);

		const slimRes = await sendRpc({
			type: "get_tree",
			expectedSessionId: sm.getSessionId(),
			slim: true,
			previewMaxChars: 200,
		});
		expect(slimRes.success).toBe(true);
		const slimData = slimRes.data as {
			tree: Array<{ entry: { message?: { content?: unknown[] } } }>;
			leafId: string;
		};
		expect(slimData.leafId).toBe(u2);
		const firstContent = slimData.tree[0].entry.message?.content as Array<Record<string, unknown>>;
		expect(String(firstContent[0].text).length).toBe(200);
		expect(firstContent[1]).toEqual({ type: "image" });

		const labelRes = await sendRpc({ type: "set_label", targetId: u1, label: "  checkpoint  " });
		expect(labelRes).toMatchObject({ success: true, data: { targetId: u1, label: "checkpoint" } });
		expect(sm.getLabel(u1)).toBe("checkpoint");

		const clearLabelRes = await sendRpc({ type: "set_label", targetId: u1, label: "" });
		expect(clearLabelRes).toMatchObject({ success: true, data: { targetId: u1, label: null } });
		expect(sm.getLabel(u1)).toBeUndefined();

		const navRes = await sendRpc({ type: "navigate_tree", targetId: a1, summarize: false });
		expect(navRes).toMatchObject({
			success: true,
			data: { cancelled: false, requestedTargetId: a1, leafId: a1 },
		});
		expect(sm.getLeafId()).toBe(a1);

		const pkgRes = await sendRpc({ type: "get_package_resources" });
		expect(pkgRes.success).toBe(true);
		expect((pkgRes.data as { paths: string[] }).paths).toContain(extPath);

		const reloadRes = await sendRpc({ type: "reload" });
		expect(reloadRes).toMatchObject({ success: true, data: { reloaded: true } });
	});

	it("serializes a deep session tree flat, in branch order with labels", async () => {
		const { session } = await startFixtureRpc();
		const sm = session.sessionManager;
		const root = sm.appendMessage({ role: "user", content: "root", timestamp: 1 });
		for (let i = 0; i < 7_000; i++) sm.appendMessage({ role: "user", content: "next", timestamp: i + 2 });
		const oldLeaf = sm.getLeafId();
		sm.branch(root);
		const fork = sm.appendMessage({ role: "user", content: "fork", timestamp: 9_000 });
		sm.appendLabelChange(fork, "checkpoint");
		const result = await sendRpc({ type: "get_tree", flat: true, expectedSessionId: sm.getSessionId() });
		expect(result.success).toBe(true);
		const data = result.data as { tree: Array<{ entry: { id: string }; parentId: string | null; label?: string }> };
		expect(data.tree).toHaveLength(7_003);
		expect(data.tree[0]).toMatchObject({ entry: { id: root }, parentId: null });
		expect(data.tree[7_000].entry.id).toBe(oldLeaf);
		expect(data.tree[7_001]).toMatchObject({ entry: { id: fork }, parentId: root, label: "checkpoint" });
	});

	it("reads only the requested entry view without changing full entry reads", async () => {
		const { session } = await startFixtureRpc();
		const sm = session.sessionManager;
		const image = { type: "image" as const, data: "A".repeat(4_000), mimeType: "image/png" };
		const u1 = sm.appendMessage({ role: "user", content: [image], timestamp: 1 });
		const summary = "summary ".repeat(400);
		const k1 = sm.appendCompaction(summary, u1, 80_000, { readFiles: ["a.ts"], idleMs: 7_200_000 });
		const a1 = sm.appendMessage(makeAssistant("not part of the compaction view"));
		const full = await sendRpc({ type: "get_entries" });
		expect(full).toMatchObject({ data: { entries: [{ message: { content: [image] } }, { id: k1 }, { id: a1 }] } });
		const preview = await sendRpc({ type: "get_entries", view: "preview" });
		const previewData = preview.data as { entries: Array<{ message?: { content: unknown[] }; summary?: string }> };
		expect(previewData.entries[0].message?.content).toEqual([{ type: "image" }]);
		expect(previewData.entries[1].summary?.length).toBe(1024);
		const history = await sendRpc({ type: "get_entries", view: "compaction", since: u1 });
		expect(history.data).toEqual({
			entries: [
				expect.objectContaining({
					id: k1,
					parentId: u1,
					summary,
					tokensBefore: 80_000,
					details: { idleMs: 7_200_000 },
				}),
				expect.objectContaining({
					id: a1,
					message: { role: "assistant", stopReason: "stop", usage: { input: 10, cacheRead: 0, cacheWrite: 0 } },
				}),
			],
			leafId: a1,
		});
		expect(await sendRpc({ type: "get_entries", view: "leaf" })).toMatchObject({
			success: true,
			data: { entries: [], leafId: a1 },
		});
		expect(await sendRpc({ type: "get_entries", view: "leaf", expectedSessionId: "stale" })).toMatchObject({
			success: false,
			error: "Session changed",
		});
	});

	it.each([false, true])("keeps the message stream intact with compact events = %s", async (compactEvents) => {
		const { session } = await startFixtureRpc({ compactEvents });
		const text = "long user input ".repeat(4096);
		const result = await sendRpc({ type: "prompt", message: text });
		expect(result.success).toBe(true);
		await session.waitForIdle();
		const events = parseLines();
		expect(events).toContainEqual(
			expect.objectContaining({
				type: "message_start",
				message: expect.objectContaining({ role: "user", content: [{ type: "text", text }] }),
			}),
		);
		expect(events).toContainEqual(
			expect.objectContaining({ type: "message_end", message: expect.objectContaining({ role: "assistant" }) }),
		);
		const turn = events.find((event) => event.type === "turn_end");
		const end = events.find((event) => event.type === "agent_end");
		if (compactEvents) {
			expect(turn).toEqual({ type: "turn_end" });
			expect(end).toEqual({ type: "agent_end", willRetry: false });
		} else {
			expect(turn).toMatchObject({ message: { role: "assistant" }, toolResults: [] });
			expect(end).toMatchObject({ messages: expect.any(Array), willRetry: false });
		}
	});

	it("reports and prepares idle compaction", async () => {
		const { session } = await startFixtureRpc();
		expect(await sendRpc({ type: "get_state" })).toMatchObject({ data: { idleCompactionPending: false } });
		expect(await sendRpc({ type: "prepare_idle_compaction" })).toMatchObject({
			success: true,
			data: { status: "skipped" },
		});
		vi.spyOn(session, "idleCompactionPending", "get").mockReturnValue(true);
		vi.spyOn(session, "prepareIdleCompaction").mockResolvedValue("ready");
		expect(await sendRpc({ type: "get_state" })).toMatchObject({ data: { idleCompactionPending: true } });
		expect(await sendRpc({ type: "prepare_idle_compaction" })).toMatchObject({ data: { status: "ready" } });
	});

	it("supports scoped models, project trust, and model_select stdout events", async () => {
		const { tempDir, modelB } = await startFixtureRpc();

		const scoped = await sendRpc({ type: "get_scoped_models" });
		expect(scoped.success).toBe(true);
		expect((scoped.data as { scoped: Array<{ id: string; thinkingLevel?: string }> }).scoped).toEqual([
			expect.objectContaining({ provider: "anthropic", id: "claude-sonnet-4-6", thinkingLevel: "medium" }),
		]);

		const savedScope = await sendRpc({ type: "set_scoped_models", patterns: ["anthropic/claude-haiku-4-5"] });
		expect(savedScope).toMatchObject({
			success: true,
			data: { patterns: ["anthropic/claude-haiku-4-5"], effective: "next-session" },
		});
		expect(JSON.parse(readFileSync(join(tempDir, "settings.json"), "utf8")).enabledModels).toEqual([
			"anthropic/claude-haiku-4-5",
		]);

		const trustBefore = await sendRpc({ type: "get_project_trust" });
		expect(trustBefore).toMatchObject({
			success: true,
			data: { decision: null, effectiveTrusted: false },
		});

		const trustSaved = await sendRpc({ type: "set_project_trust", decision: true });
		expect(trustSaved).toMatchObject({
			success: true,
			data: { decision: true },
		});
		expect(Object.values(JSON.parse(readFileSync(join(tempDir, "trust.json"), "utf8")))).toContain(true);

		const modelRes = await sendRpc({ type: "set_model", provider: modelB.provider, modelId: modelB.id });
		expect(modelRes.success).toBe(true);
		const modelSelectEvents = parseLines().filter((item) => item.type === "model_select");
		expect(modelSelectEvents.length).toBeGreaterThanOrEqual(1);
		expect(modelSelectEvents[modelSelectEvents.length - 1]).toMatchObject({
			type: "model_select",
			source: "set",
			model: expect.objectContaining({ provider: modelB.provider, id: modelB.id }),
		});
	});

	it("supports append_external_turn (including large payload and continuation) and append_external_compaction", async () => {
		const { session } = await startFixtureRpc();
		const sessionId = session.sessionId;

		const hugeTools = Array.from({ length: 120 }, (_, i) => ({
			id: `tool-${i}`,
			name: `read_${i}`,
			output: "X".repeat(2500),
		}));
		const turnRes = await sendRpc({
			type: "append_external_turn",
			sessionId,
			user: "large turn",
			userImages: [{ data: "iVBORw0KGgo=", mimeType: "image/png" }],
			steps: [{ text: "completed", tools: hugeTools, thinking: "thought", thinkingMs: 42, timestamp: 2000 }],
			model: "gemini-4-neon",
			startedAt: 1000,
			endedAt: 2000,
			status: "stop",
		});
		expect(turnRes.success).toBe(true);
		const turnData = turnRes.data as { userId: string; assistantId: string; assistantIds: string[] };
		expect(turnData.userId).toBeTruthy();
		expect(session.sessionManager.getLeafId()).toBe(turnData.assistantId);

		const contRes = await sendRpc({
			type: "append_external_turn",
			sessionId,
			continuation: true,
			steps: [{ text: "continued", timestamp: 2500 }],
			model: "gemini-4-neon",
			startedAt: 2100,
			endedAt: 2500,
			status: "stop",
		});
		expect(contRes.success).toBe(true);
		const contData = contRes.data as { userId?: string; assistantId: string };
		expect(contData.userId).toBeUndefined();
		expect(session.sessionManager.getLeafId()).toBe(contData.assistantId);

		const compRes = await sendRpc({
			type: "append_external_compaction",
			sessionId,
			summary: "## Goal\nSummary",
			firstKeptEntryId: contData.assistantId,
			tokensBefore: 120_000,
			details: { antigravity: true },
		});
		expect(compRes.success).toBe(true);
		const compData = compRes.data as { entryId: string };
		expect(session.sessionManager.getLeafId()).toBe(compData.entryId);

		const wrongSession = await sendRpc({
			type: "append_external_turn",
			sessionId: "other-session",
			user: "no",
			assistant: "no",
			model: "m",
			startedAt: 1,
			endedAt: 2,
		});
		expect(wrongSession.success).toBe(false);
	});

	it("applies per-turn model/thinking overrides and in-memory pendingModelSwitch across automated and user turns", async () => {
		const observed: Array<{ modelId: string; reasoning: string | undefined }> = [];
		const { session, modelA, modelB } = await startFixtureRpc({
			responseDelayMs: 60,
			onStream: (modelId, reasoning) => {
				observed.push({ modelId, reasoning });
			},
		});

		const badIdle = await sendRpc({
			type: "prompt",
			message: "should fail before running",
			model: { provider: "anthropic", modelId: "does-not-exist" },
		});
		expect(badIdle.success).toBe(false);
		expect(observed).toHaveLength(0);

		const idlePrompt = await sendRpc({
			type: "prompt",
			message: "turn 1 with modelB",
			model: { provider: modelB.provider, modelId: modelB.id },
			thinkingLevel: "high",
		});
		expect(idlePrompt).toMatchObject({ success: true, data: { disposition: "started" } });

		const pendingRes = await sendRpc({
			type: "set_runtime_config",
			pendingModelSwitch: { model: { provider: modelA.provider, modelId: modelA.id }, thinkingLevel: "low" },
		});
		expect(pendingRes).toMatchObject({
			success: true,
			data: {
				pendingModelSwitch: { model: { provider: modelA.provider, modelId: modelA.id }, thinkingLevel: "low" },
			},
		});

		const autoFollow = await sendRpc({
			type: "follow_up",
			message: "host notification",
			automated: true,
		});
		expect(autoFollow).toMatchObject({ success: true, data: { disposition: "queued" } });

		const userFollow = await sendRpc({
			type: "follow_up",
			message: "real user follow-up",
		});
		expect(userFollow).toMatchObject({ success: true, data: { disposition: "queued" } });

		const explicitFollow = await sendRpc({
			type: "follow_up",
			message: "explicit override turn",
			model: { provider: modelB.provider, modelId: modelB.id },
			thinkingLevel: "medium",
		});
		expect(explicitFollow).toMatchObject({ success: true, data: { disposition: "queued" } });

		await session.waitForIdle();
		expect(observed.map((entry) => entry.modelId)).toEqual([modelB.id, modelB.id, modelA.id, modelB.id]);
		expect(observed[0].reasoning).toBe("high");
		expect(observed[2].reasoning).toBe("low");
		expect(observed[3].reasoning).toBe("medium");

		const appliedEvents = parseLines().filter((line) => line.type === "pending_model_switch_applied");
		expect(appliedEvents.length).toBeGreaterThanOrEqual(1);
		expect(appliedEvents[0]).toMatchObject({
			type: "pending_model_switch_applied",
			applied: true,
		});
		expect(session.getPendingModelSwitch()).toBeNull();
	});
});
