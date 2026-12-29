import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentMessage, AgentTool } from "@earendil-works/pi-agent-core";
import {
	type AssistantMessage,
	createAssistantMessageEventStream,
	fauxAssistantMessage,
	fauxToolCall,
	getCurrentTools,
	type Model,
} from "@earendil-works/pi-ai";
import { Type } from "typebox";
import { afterEach, describe, expect, it } from "vitest";
import type { AgentSessionEvent } from "../../src/core/agent-session.ts";
import {
	type CapturedProviderRequest,
	captureMessageMark,
	FAST_COMPACTION_DIAGNOSTIC_ENTRY_TYPE,
} from "../../src/core/compaction/fast-compaction.ts";
import { estimateTokens } from "../../src/core/compaction/index.ts";
import { SessionManager, type UsageEntry } from "../../src/core/session-manager.ts";
import { createHarness, type Harness } from "./harness.ts";

// Inkstone's compaction line: the smaller of 400k tokens and 90% of the window.
const COMPACTION_SETTINGS = {
	enabled: true,
	strategy: "fast" as const,
	maxTokens: 400_000,
	windowRatio: 0.9,
	reinjectFiles: false,
	historySnapshot: false,
};
const SUMMARY_TEXT = "## Goal\nFinish the long task.\n\n## Progress\nRead the files; kept going.";

interface Scenario {
	contextWindow: number;
	/** Optional override for the compaction token cap (defaults to 400k). */
	maxTokens?: number;
	/** Characters in the opening prompt (about four per token). */
	promptChars: number;
	/** Characters returned by each tool call. */
	toolResultChars: number;
	/** Tool calls in each prompt's run; one entry per prompt. */
	runs: number[];
	turnDelayMs: number;
	summaryDelayMs: number;
	/** How each summary request ends, in request order; requests past the list are answered. */
	summaries?: Array<"answer" | "hang" | "error">;
	/** Replaces the time limit the fast compaction stages share. */
	fastLimitMs?: number;
	sessionManager?: SessionManager;
	onCompactionStart?: (harness: Harness) => void;
	/** Optional hook called on each main model request (1-based). Returning "hang" holds the stream until aborted. */
	onMainRequest?: (requestNo: number, harness: Harness) => "hang" | undefined;
}

interface Run {
	harness: Harness;
	summaryCalls: () => number;
	compactions: () => Array<{ ms: number; precompacted: boolean; path?: string }>;
	/** Persisted compaction notes, as `path/category`. */
	notes: () => string[];
	/** Persisted usage entries of background summaries. */
	precompactUsage: () => UsageEntry[];
}

const harnesses: Harness[] = [];

afterEach(() => {
	while (harnesses.length > 0) harnesses.pop()?.cleanup();
});

function usage(totalTokens: number): AssistantMessage["usage"] {
	return {
		input: totalTokens,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

/**
 * A session on an OpenAI Responses-shaped model whose stream function answers the agent's own
 * requests with tool calls and every other request (a compaction summary) with SUMMARY_TEXT.
 * Main requests are captured the way the SDK captures them, so the prefix fast path can run.
 */
async function startScenario(scenario: Scenario): Promise<Run> {
	const workTool: AgentTool = {
		name: "work",
		label: "Work",
		description: "Does one step of the task",
		parameters: Type.Object({}),
		execute: async () => ({ content: [{ type: "text", text: "r".repeat(scenario.toolResultChars) }], details: {} }),
	};
	const harness = await createHarness({
		models: [{ id: "small-window", contextWindow: scenario.contextWindow, maxTokens: 128_000 }],
		settings: {
			compaction: {
				...COMPACTION_SETTINGS,
				...(scenario.maxTokens !== undefined ? { maxTokens: scenario.maxTokens } : {}),
			},
			retry: { enabled: false },
		},
		tools: [workTool],
		sessionManager: scenario.sessionManager,
	});
	harnesses.push(harness);
	const model: Model<string> = { ...harness.getModel(), api: "openai-responses" };
	harness.session.agent.state.model = model;
	const lastRequest: { current?: CapturedProviderRequest } = {};
	(harness.session as unknown as { _lastProviderRequestRef: typeof lastRequest })._lastProviderRequestRef =
		lastRequest;

	if (scenario.fastLimitMs !== undefined) {
		(harness.session as unknown as { _fastCompactionTimeLimitMs: number })._fastCompactionTimeLimitMs =
			scenario.fastLimitMs;
	}

	let toolCallsLeft = 0;
	let mainRequests = 0;
	let summaryCalls = 0;
	harness.session.agent.streamFunction = (requestModel, context, options) => {
		const stream = createAssistantMessageEventStream();
		// Summary requests carry no tools; the agent's own requests carry the work tool.
		const isMainRequest = getCurrentTools(context.messages).length > 0;
		const tokens = context.messages.reduce((sum, message) => sum + estimateTokens(message as AgentMessage), 0);
		const fail = (reason: "aborted" | "error", errorMessage: string) =>
			stream.push({
				type: "error",
				reason,
				error: {
					...fauxAssistantMessage("", { stopReason: reason, errorMessage }),
					api: requestModel.api,
					provider: requestModel.provider,
					model: requestModel.id,
				},
			});
		if (isMainRequest) {
			mainRequests++;
			lastRequest.current = {
				payload: { input: context.messages.map((message) => ({ role: message.role })) },
				provider: requestModel.provider,
				modelId: requestModel.id,
				api: requestModel.api,
				mark: captureMessageMark(context.messages.at(-1) as AgentMessage)!,
			};
			if (scenario.onMainRequest?.(mainRequests, harness) === "hang") {
				if (options?.signal?.aborted) fail("aborted", "Request was aborted");
				else
					options?.signal?.addEventListener("abort", () => fail("aborted", "Request was aborted"), { once: true });
				return stream;
			}
		} else {
			summaryCalls++;
			const outcome = scenario.summaries?.[summaryCalls - 1] ?? "answer";
			if (outcome !== "answer") {
				if (outcome === "error") setTimeout(() => fail("error", "400 bad request"), scenario.summaryDelayMs);
				else
					options?.signal?.addEventListener("abort", () => fail("aborted", "Request was aborted"), { once: true });
				return stream;
			}
		}
		const content = !isMainRequest
			? fauxAssistantMessage(SUMMARY_TEXT)
			: toolCallsLeft-- > 0
				? fauxAssistantMessage(fauxToolCall("work", {}), { stopReason: "toolUse" })
				: fauxAssistantMessage("done");
		setTimeout(
			() => {
				const message: AssistantMessage = {
					...content,
					api: requestModel.api,
					provider: requestModel.provider,
					model: requestModel.id,
					usage: usage(tokens),
				};
				stream.push({ type: "done", reason: message.stopReason === "toolUse" ? "toolUse" : "stop", message });
			},
			isMainRequest ? scenario.turnDelayMs : scenario.summaryDelayMs,
		);
		return stream;
	};

	const compactions: Array<{ ms: number; precompacted: boolean; path?: string }> = [];
	let startedAt = 0;
	harness.session.subscribe((event: AgentSessionEvent) => {
		if (event.type === "compaction_start") {
			startedAt = Date.now();
			scenario.onCompactionStart?.(harness);
		}
		if (event.type === "compaction_end" && event.result) {
			const details = event.result.details as { precompacted?: boolean; path?: string } | undefined;
			compactions.push({
				ms: Date.now() - startedAt,
				precompacted: details?.precompacted === true,
				path: details?.path,
			});
		}
	});

	for (const [index, toolCalls] of scenario.runs.entries()) {
		toolCallsLeft = toolCalls;
		await harness.session.prompt(index === 0 ? `start long task ${"p".repeat(scenario.promptChars)}` : "keep going");
	}
	return {
		harness,
		summaryCalls: () => summaryCalls,
		compactions: () => compactions,
		notes: () =>
			harness.sessionManager.getEntries().flatMap((entry) => {
				if (entry.type !== "custom" || entry.customType !== FAST_COMPACTION_DIAGNOSTIC_ENTRY_TYPE) return [];
				const note = entry.data as { path: string; category: string };
				return [`${note.path}/${note.category}`];
			}),
		precompactUsage: () =>
			harness.sessionManager
				.getEntries()
				.filter((entry): entry is UsageEntry => entry.type === "usage" && entry.kind === "precompact"),
	};
}

// Inkstone compacts a 272k GPT window at 244.8k and warms its summary from 195.8k, a 49k band.
// A 1M window compacts at the 400k cap and warms from 320k. Each tool result adds about 20k tokens.
const WINDOWS = [
	{ name: "272k window", contextWindow: 272_000, promptChars: 600_000 },
	{ name: "1M window", contextWindow: 1_000_000, promptChars: 1_200_000 },
];

describe("AgentSession background precompaction", () => {
	// One run of tool calls crosses the whole band without stopping, so the summary has to be
	// warmed between tool calls; before, it was warmed only when a run ended inside the band.
	it.each(WINDOWS)(
		"uses a summary warmed between tool calls when one run crosses the threshold ($name)",
		async (window) => {
			const run = await startScenario({
				...window,
				toolResultChars: 80_000,
				runs: [6],
				turnDelayMs: 150,
				summaryDelayMs: 100,
			});

			expect(run.compactions()).toHaveLength(1);
			expect(run.compactions()[0].precompacted).toBe(true);
			expect(run.compactions()[0].ms).toBeLessThan(100);
			expect(run.summaryCalls()).toBe(1);
			expect(run.harness.session.getLastAssistantText()).toBe("done");
		},
	);

	it.each(WINDOWS)("uses a summary warmed when an earlier run ended inside the band ($name)", async (window) => {
		const run = await startScenario({
			...window,
			toolResultChars: 80_000,
			runs: [3, 3],
			turnDelayMs: 150,
			summaryDelayMs: 100,
		});

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(true);
		expect(run.compactions()[0].ms).toBeLessThan(100);
		expect(run.summaryCalls()).toBe(1);
	});

	const CROSSING = { ...WINDOWS[0], toolResultChars: 80_000, runs: [6], turnDelayMs: 20, summaryDelayMs: 10 };
	const INSIDE_BAND = { ...WINDOWS[0], toolResultChars: 80_000, runs: [3], turnDelayMs: 20, summaryDelayMs: 10 };

	it("leaves an unanswered background summary for the default compaction at the time limit", async () => {
		const run = await startScenario({ ...CROSSING, summaries: ["hang"], fastLimitMs: 200 });

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(false);
		expect(run.compactions()[0].ms).toBeGreaterThanOrEqual(190);
		expect(run.compactions()[0].ms).toBeLessThan(600);
		expect(run.notes()).toEqual(["precompact/timeout", "pi-default/timeout"]);
		expect(run.harness.session.getLastAssistantText()).toBe("done");
	});

	// Before, the prefix request, the chunked request and the default compaction each waited in turn.
	it("does not start another fast stage after the shared time limit", async () => {
		const run = await startScenario({
			...CROSSING,
			summaries: ["error", "hang", "answer", "answer"],
			fastLimitMs: 200,
		});

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].ms).toBeLessThan(600);
		expect(run.notes()).toEqual(["precompact/error", "pi-default/timeout"]);
		expect(run.harness.session.getLastAssistantText()).toBe("done");
	});

	it("stops at once when the user stops a compaction that waits for its background summary", async () => {
		let stoppedAt = 0;
		const ends: Array<{ aborted: boolean; msAfterStop: number }> = [];
		const run = await startScenario({
			...CROSSING,
			summaries: ["hang"],
			onCompactionStart: (harness) => {
				// The run goes on after the stop, so its next step starts another compaction.
				if (stoppedAt > 0) return;
				harness.session.subscribe((event) => {
					if (event.type === "compaction_end") {
						ends.push({ aborted: event.aborted, msAfterStop: Date.now() - stoppedAt });
					}
				});
				setTimeout(() => {
					stoppedAt = Date.now();
					harness.session.abortCompaction();
				}, 50);
			},
		});

		expect(ends[0].aborted).toBe(true);
		expect(ends[0].msAfterStop).toBeLessThan(200);
		expect(run.notes()).toEqual(["precompact/discarded"]);
	});

	it("leaves the note on the branch that a navigation leaves", async () => {
		const run = await startScenario(INSIDE_BAND);
		await new Promise((resolve) => setTimeout(resolve, 30));
		const manager = run.harness.sessionManager;
		const oldLeafId = manager.getLeafId();
		const target = manager
			.getEntries()
			.find((entry) => entry.type === "message" && entry.message.role === "assistant")!;

		await run.harness.session.navigateTree(target.id);

		expect(run.notes()).toEqual(["precompact/discarded"]);
		expect(manager.getEntries().find((entry) => entry.type === "custom")?.parentId).toBe(oldLeafId);
		expect(manager.getLeafId()).toBe(target.id);
	});

	it("writes the note to an existing session file only", async () => {
		const dir = mkdtempSync(join(tmpdir(), "pi-precompact-notes-"));
		try {
			const kept = await startScenario({ ...INSIDE_BAND, sessionManager: SessionManager.create(dir, dir) });
			const keptFile = kept.harness.session.sessionFile!;
			kept.harness.session.dispose();
			expect(readFileSync(keptFile, "utf8")).toContain('"path":"precompact"');

			const deleted = await startScenario({ ...INSIDE_BAND, sessionManager: SessionManager.create(dir, dir) });
			const deletedFile = deleted.harness.session.sessionFile!;
			rmSync(deletedFile);
			deleted.harness.session.dispose();
			expect(existsSync(deletedFile)).toBe(false);
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});

	it("records the usage of a finished background summary that is discarded", async () => {
		const run = await startScenario(INSIDE_BAND);
		await expect.poll(run.summaryCalls).toBe(1);
		await new Promise((resolve) => setTimeout(resolve, 30));
		const before = run.harness.session.getSessionStats().overheadUsage.input;

		run.harness.session.abortCompaction();

		expect(run.compactions()).toHaveLength(0);
		expect(run.notes()).toEqual(["precompact/discarded"]);
		expect(run.precompactUsage()).toHaveLength(1);
		expect(run.precompactUsage()[0].model).toBe("small-window");
		expect(run.harness.session.getSessionStats().overheadUsage.input - before).toBe(
			run.precompactUsage()[0].usage.input,
		);
		run.harness.session.abortCompaction();
		expect(run.notes()).toHaveLength(1);
	});

	it("records a finished background summary when the session closes", async () => {
		const run = await startScenario(INSIDE_BAND);
		await new Promise((resolve) => setTimeout(resolve, 30));

		run.harness.session.dispose();

		expect(run.notes()).toEqual(["precompact/discarded"]);
		expect(run.precompactUsage()).toHaveLength(1);
	});

	it("writes nothing more once a session with a running background summary is closed", async () => {
		const run = await startScenario({ ...INSIDE_BAND, summaries: ["hang"] });
		expect(run.summaryCalls()).toBe(1);

		run.harness.session.dispose();
		const entries = run.harness.sessionManager.getEntries().length;
		await new Promise((resolve) => setTimeout(resolve, 30));

		expect(run.notes()).toEqual(["precompact/discarded"]);
		expect(run.harness.sessionManager.getEntries()).toHaveLength(entries);
	});

	it("keeps no note of a background summary that was used", async () => {
		const run = await startScenario(CROSSING);

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(true);
		expect(run.notes()).toEqual([]);
		expect(run.precompactUsage()).toEqual([]);
	});

	// 300k cap warms from 240k; 220k + two 20k tool results lands at ~260k inside the warm-up band.
	const MANUAL_300K_BAND = {
		contextWindow: 1_000_000,
		maxTokens: 300_000,
		promptChars: 880_000,
		toolResultChars: 80_000,
		runs: [2],
		turnDelayMs: 20,
		summaryDelayMs: 10,
	};
	// 350k cap warms from 280k; 260k + two 20k tool results lands at ~300k inside the warm-up band.
	const MANUAL_350K_BAND = {
		contextWindow: 1_000_000,
		maxTokens: 350_000,
		promptChars: 1_040_000,
		toolResultChars: 80_000,
		runs: [2],
		turnDelayMs: 20,
		summaryDelayMs: 10,
	};
	// 400k cap (default) warms from 320k; 300k + two 20k tool results lands at ~340k inside the warm-up band.
	const MANUAL_400K_BAND = {
		contextWindow: 1_000_000,
		maxTokens: 400_000,
		promptChars: 1_200_000,
		toolResultChars: 80_000,
		runs: [2],
		turnDelayMs: 20,
		summaryDelayMs: 10,
	};
	// 400k window caps at 360k (90%) and warms from 288k (80%); ~300k is already inside the warm-up band.
	const MANUAL_400K_WINDOW_BAND = {
		contextWindow: 400_000,
		maxTokens: 400_000,
		promptChars: 1_040_000,
		toolResultChars: 80_000,
		runs: [2],
		turnDelayMs: 20,
		summaryDelayMs: 10,
	};

	it.each([
		{ name: "300k cap (~260k manual)", scenario: MANUAL_300K_BAND },
		{ name: "350k cap (~300k manual)", scenario: MANUAL_350K_BAND },
		{ name: "400k cap (~340k manual)", scenario: MANUAL_400K_BAND },
		{ name: "400k window (~300k manual)", scenario: MANUAL_400K_WINDOW_BAND },
		{ name: "272k window (~210k manual)", scenario: INSIDE_BAND },
	])(
		"reuses a finished background summary on manual compaction before the auto threshold ($name)",
		async ({ scenario }) => {
			const run = await startScenario(scenario);
			await expect.poll(run.summaryCalls).toBe(1);
			await new Promise((resolve) => setTimeout(resolve, 40));

			const result = await run.harness.session.compact();

			expect(run.compactions()).toHaveLength(1);
			expect(run.compactions()[0].precompacted).toBe(true);
			expect(run.compactions()[0].path).toBe("prefix");
			expect(run.compactions()[0].ms).toBeLessThan(100);
			expect(run.summaryCalls()).toBe(1);
			expect(run.notes()).toEqual([]);
			expect(run.precompactUsage()).toEqual([]);
			expect(result.summary).toContain("Finish the long task.");
			expect(run.harness.session.getLastAssistantText()).toBe("done");
		},
	);

	it("uses synchronous prefix fast path (not chunked) when manually compacting below the 80% precompact line (400k cap at ~300k)", async () => {
		const run = await startScenario({
			contextWindow: 1_000_000,
			maxTokens: 400_000,
			promptChars: 1_040_000,
			toolResultChars: 80_000,
			runs: [2],
			turnDelayMs: 20,
			summaryDelayMs: 10,
		});
		// ~300k is below 400k * 0.8 = 320k, so background precompaction has not started.
		expect(run.summaryCalls()).toBe(0);

		const result = await run.harness.session.compact();

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(false);
		expect(run.compactions()[0].path).toBe("prefix");
		expect(run.summaryCalls()).toBe(1);
		expect(run.notes()).toEqual([]);
		expect(result.summary).toContain("Finish the long task.");
	});

	it("reuses a background summary warmed at agent_end (no tool calls) on manual compaction", async () => {
		const run = await startScenario({
			contextWindow: 1_000_000,
			maxTokens: 350_000,
			promptChars: 1_040_000,
			toolResultChars: 0,
			runs: [0],
			turnDelayMs: 20,
			summaryDelayMs: 10,
		});
		// First turn (~260k) is still below the 280k precompaction line.
		expect(run.summaryCalls()).toBe(0);

		// Second turn pushes context to ~300k and warms the summary at agent_end.
		await run.harness.session.prompt(`second turn ${"q".repeat(160_000)}`);
		await expect.poll(run.summaryCalls).toBe(1);
		await new Promise((resolve) => setTimeout(resolve, 40));

		const result = await run.harness.session.compact();

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(true);
		expect(run.compactions()[0].ms).toBeLessThan(100);
		expect(run.summaryCalls()).toBe(1);
		expect(run.notes()).toEqual([]);
		expect(run.precompactUsage()).toEqual([]);
		expect(result.summary).toContain("Finish the long task.");
	});

	it("waits for an in-flight background summary on manual compaction instead of starting a second request", async () => {
		const run = await startScenario({ ...MANUAL_350K_BAND, summaryDelayMs: 220 });
		await expect.poll(run.summaryCalls).toBe(1);

		const result = await run.harness.session.compact();

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(true);
		expect(run.compactions()[0].ms).toBeGreaterThanOrEqual(80);
		expect(run.summaryCalls()).toBe(1);
		expect(run.notes()).toEqual([]);
		expect(run.precompactUsage()).toEqual([]);
		expect(result.summary).toContain("Finish the long task.");
	});

	it("reuses the warmed summary after extra turns inside the band and keeps post-anchor messages verbatim", async () => {
		const run = await startScenario(MANUAL_350K_BAND);
		await expect.poll(run.summaryCalls).toBe(1);
		await new Promise((resolve) => setTimeout(resolve, 40));

		await run.harness.session.prompt("follow-up note that must stay verbatim");
		const result = await run.harness.session.compact();

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(true);
		expect(run.summaryCalls()).toBe(1);
		expect(run.notes()).toEqual([]);
		expect(result.summary).toContain("Finish the long task.");
		const keptTexts = run.harness.session.messages
			.filter((m) => m.role === "user")
			.map((m) =>
				typeof m.content === "string" ? m.content : m.content.map((c) => ("text" in c ? c.text : "")).join(""),
			);
		expect(keptTexts.some((text) => text.includes("follow-up note that must stay verbatim"))).toBe(true);
	});

	it("treats whitespace-only custom instructions as empty and still reuses the background summary", async () => {
		const run = await startScenario(MANUAL_350K_BAND);
		await expect.poll(run.summaryCalls).toBe(1);
		await new Promise((resolve) => setTimeout(resolve, 40));

		await run.harness.session.compact("   \n\t  ");

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(true);
		expect(run.summaryCalls()).toBe(1);
		expect(run.notes()).toEqual([]);
	});

	it("discards the background summary and runs fresh compaction when custom instructions are provided", async () => {
		const run = await startScenario(MANUAL_350K_BAND);
		await expect.poll(run.summaryCalls).toBe(1);
		await new Promise((resolve) => setTimeout(resolve, 40));

		await run.harness.session.compact("Focus on the SQL migration steps");

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(false);
		expect(run.summaryCalls()).toBe(2);
		expect(run.notes()).toEqual(["precompact/discarded"]);
		expect(run.precompactUsage()).toHaveLength(1);
	});

	it("preserves and reuses a background summary warmed between tool calls when manual compaction aborts a live turn", async () => {
		let compactPromise: Promise<unknown> | undefined;
		const run = await startScenario({
			...INSIDE_BAND,
			turnDelayMs: 60,
			summaryDelayMs: 10,
			onMainRequest: (requestNo, harness) => {
				// Request 4 starts right after the 3rd tool result pushed context into the warm-up band.
				if (requestNo !== 4) return;
				setTimeout(() => {
					compactPromise = harness.session.compact();
				}, 40);
				return "hang";
			},
		});

		await expect.poll(() => compactPromise !== undefined).toBe(true);
		await compactPromise;

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(true);
		expect(run.summaryCalls()).toBe(1);
		expect(run.notes()).toEqual([]);
		expect(run.precompactUsage()).toEqual([]);
	});

	it("stops at once when the user aborts a manual compaction waiting on a hanging background summary", async () => {
		const run = await startScenario({ ...MANUAL_350K_BAND, summaries: ["hang"] });
		await expect.poll(run.summaryCalls).toBe(1);

		let stoppedAt = 0;
		const ends: Array<{ aborted: boolean; msAfterStop: number }> = [];
		run.harness.session.subscribe((event) => {
			if (event.type === "compaction_end") {
				ends.push({ aborted: event.aborted, msAfterStop: Date.now() - stoppedAt });
			}
		});
		setTimeout(() => {
			stoppedAt = Date.now();
			run.harness.session.abortCompaction();
		}, 50);

		await expect(run.harness.session.compact()).rejects.toThrow(/cancelled/i);
		expect(ends[0].aborted).toBe(true);
		expect(ends[0].msAfterStop).toBeLessThan(200);
		expect(run.notes()).toEqual(["precompact/discarded"]);
	});

	it("falls back cleanly on manual compaction when a hanging background summary exceeds the shared time limit", async () => {
		const run = await startScenario({ ...MANUAL_350K_BAND, summaries: ["hang"], fastLimitMs: 200 });
		await expect.poll(run.summaryCalls).toBe(1);

		await run.harness.session.compact();

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(false);
		expect(run.compactions()[0].ms).toBeGreaterThanOrEqual(190);
		expect(run.compactions()[0].ms).toBeLessThan(600);
		expect(run.notes()).toEqual(["precompact/timeout", "pi-default/timeout"]);
	});

	it("falls back to synchronous compaction on manual compact if a context_edit invalidates the warmed anchor", async () => {
		const run = await startScenario(MANUAL_350K_BAND);
		await expect.poll(run.summaryCalls).toBe(1);
		await new Promise((resolve) => setTimeout(resolve, 40));

		const target = run.harness.sessionManager
			.getBranch()
			.find((entry) => entry.type === "message" && entry.message.role === "user")!;
		run.harness.sessionManager.appendContextEdit(target.id, null);

		await run.harness.session.compact();

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(false);
		expect(run.summaryCalls()).toBe(2);
		expect(run.notes()).toEqual(["precompact/discarded"]);
		expect(run.precompactUsage()).toHaveLength(1);
	});

	it("falls back to synchronous compaction on manual compact if the background summary already failed", async () => {
		const run = await startScenario({ ...MANUAL_350K_BAND, summaries: ["error", "answer"] });
		await expect.poll(run.summaryCalls).toBe(1);
		await new Promise((resolve) => setTimeout(resolve, 40));

		await run.harness.session.compact();

		expect(run.compactions()).toHaveLength(1);
		expect(run.compactions()[0].precompacted).toBe(false);
		expect(run.summaryCalls()).toBe(2);
		expect(run.notes()).toEqual(["precompact/error"]);
	});

	it("still cancels a warmed background summary when abort() is called directly", async () => {
		const run = await startScenario(MANUAL_350K_BAND);
		await expect.poll(run.summaryCalls).toBe(1);
		await new Promise((resolve) => setTimeout(resolve, 40));

		await run.harness.session.abort();

		expect(run.notes()).toEqual(["precompact/discarded"]);
		expect(run.precompactUsage()).toHaveLength(1);
	});
});
