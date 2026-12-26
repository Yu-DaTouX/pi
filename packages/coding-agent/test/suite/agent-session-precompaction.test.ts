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
}

interface Run {
	harness: Harness;
	summaryCalls: () => number;
	compactions: () => Array<{ ms: number; precompacted: boolean }>;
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
		settings: { compaction: COMPACTION_SETTINGS, retry: { enabled: false } },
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
	let summaryCalls = 0;
	harness.session.agent.streamFunction = (requestModel, context, options) => {
		const stream = createAssistantMessageEventStream();
		// Summary requests carry no tools; the agent's own requests carry the work tool.
		const isMainRequest = getCurrentTools(context.messages).length > 0;
		const tokens = context.messages.reduce((sum, message) => sum + estimateTokens(message as AgentMessage), 0);
		if (isMainRequest) {
			lastRequest.current = {
				payload: { input: context.messages.map((message) => ({ role: message.role })) },
				provider: requestModel.provider,
				modelId: requestModel.id,
				api: requestModel.api,
				mark: captureMessageMark(context.messages.at(-1) as AgentMessage)!,
			};
		} else {
			summaryCalls++;
			const outcome = scenario.summaries?.[summaryCalls - 1] ?? "answer";
			if (outcome !== "answer") {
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

	const compactions: Array<{ ms: number; precompacted: boolean }> = [];
	let startedAt = 0;
	harness.session.subscribe((event: AgentSessionEvent) => {
		if (event.type === "compaction_start") {
			startedAt = Date.now();
			scenario.onCompactionStart?.(harness);
		}
		if (event.type === "compaction_end" && event.result) {
			const details = event.result.details as { precompacted?: boolean } | undefined;
			compactions.push({ ms: Date.now() - startedAt, precompacted: details?.precompacted === true });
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
});
