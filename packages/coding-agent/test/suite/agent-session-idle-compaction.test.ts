import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
	type AssistantMessage,
	createAssistantMessageEventStream,
	fauxAssistantMessage,
	type Model,
	type Usage,
} from "@earendil-works/pi-ai";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { AgentSession, AgentSessionEvent } from "../../src/core/agent-session.ts";
import {
	type CapturedProviderRequest,
	captureMessageMark,
	FAST_COMPACTION_DIAGNOSTIC_ENTRY_TYPE,
} from "../../src/core/compaction/fast-compaction.ts";
import {
	getIdleSummaryDelayMs,
	getPromptCacheLifetime,
	IDLE_SUMMARY_ENTRY_TYPE,
	IDLE_SUMMARY_USAGE_KIND,
} from "../../src/core/compaction/idle-compaction.ts";
import { estimateTokens } from "../../src/core/compaction/index.ts";
import type { CompactionEntry, SessionManager, UsageEntry } from "../../src/core/session-manager.ts";
import type { InlineExtension } from "../../src/index.ts";
import { createHarness, getMessageText, type Harness } from "./harness.ts";

const MINUTE = 60_000;
const SUMMARY_TEXT = "## Goal\nFinish the long task.\n\n## Progress\nRead the files; kept going.";
/** The opening prompt: about 200k tokens. */
const LONG = "x".repeat(800_000);
/** Later prompts: about 6k tokens each, so the last few make up the 20k kept verbatim. */
const RECENT = "y".repeat(24_000);

interface Options {
	opening?: string;
	idle?: boolean;
	promptCache?: Model<string>["promptCache"];
	summary?: "answer" | "error" | "uncached";
	summaryDelayMs?: number;
	sessionManager?: SessionManager;
	extensionFactories?: InlineExtension[];
	contextWindow?: number;
	/** Size of the system prompt and tools, which a compaction leaves as they are. */
	fixedTokens?: number;
}

interface Run {
	harness: Harness;
	session: AgentSession;
	/** Text of the user messages in each main request, in order. */
	requests: string[][];
	summaryCalls: () => number;
	/** Holds main answers until called. */
	holdAnswers: () => () => void;
	entries: (customType: string) => number;
	compactions: () => CompactionEntry[];
	usage: (kind: string) => UsageEntry[];
	events: AgentSessionEvent[];
}

const harnesses: Harness[] = [];

beforeEach(() => {
	vi.useFakeTimers({ toFake: ["Date", "setTimeout", "clearTimeout"], now: new Date("2026-12-31T00:00:00Z") });
});

afterEach(() => {
	while (harnesses.length > 0) harnesses.pop()?.cleanup();
	vi.useRealTimers();
});

function usage(input: number, cacheRead = 0): Usage {
	return {
		input,
		output: 0,
		cacheRead,
		cacheWrite: 0,
		totalTokens: input + cacheRead,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

/** A session whose model keeps prompts cached for an hour and answers summaries with SUMMARY_TEXT. */
async function open(options: Options = {}): Promise<Run> {
	const harness = await createHarness({
		// A reopened session finds the same model.
		provider: "cached-provider",
		models: [{ id: "cached", contextWindow: options.contextWindow ?? 1_000_000, maxTokens: 128_000 }],
		settings: {
			compaction: {
				enabled: true,
				strategy: "fast",
				maxTokens: 400_000,
				reinjectFiles: false,
				historySnapshot: false,
				idle: options.idle ?? true,
			},
			retry: { enabled: false },
		},
		sessionManager: options.sessionManager,
		extensionFactories: options.extensionFactories,
	});
	harnesses.push(harness);
	const { session, sessionManager } = harness;
	const model: Model<string> = {
		...harness.getModel(),
		api: "openai-responses",
		promptCache: "promptCache" in options ? options.promptCache : { short: 3600 },
	};
	session.agent.state.model = model;
	session.refreshContext();
	const lastRequest: { current?: CapturedProviderRequest } = {};
	(session as unknown as { _lastProviderRequestRef: typeof lastRequest })._lastProviderRequestRef = lastRequest;

	const fixedPrompt = "p".repeat((options.fixedTokens ?? 0) * 4);
	const requests: string[][] = [];
	let summaryCalls = 0;
	let held: Promise<void> | undefined;
	session.agent.streamFunction = (requestModel, context, streamOptions) => {
		const stream = createAssistantMessageEventStream();
		const messages = context.messages as AgentMessage[];
		// The placeholder context of a summary request is a single "."; its real prompt is the captured payload.
		const isSummary = messages.some((message) => message.role === "user" && getMessageText(message) === ".");
		const tokens = messages.reduce((sum, message) => sum + estimateTokens(message), 0);
		const startedAt = Date.now();
		const answer = (content: AssistantMessage, answerUsage: Usage) => {
			const message: AssistantMessage = {
				...content,
				timestamp: startedAt,
				api: requestModel.api,
				provider: requestModel.provider,
				model: requestModel.id,
				usage: answerUsage,
			};
			if (message.stopReason === "error" || message.stopReason === "aborted") {
				stream.push({ type: "error", reason: message.stopReason, error: message });
			} else {
				stream.push({ type: "done", reason: "stop", message });
			}
		};
		streamOptions?.signal?.addEventListener(
			"abort",
			() => answer(fauxAssistantMessage("", { stopReason: "aborted", errorMessage: "aborted" }), usage(0)),
			{ once: true },
		);
		if (isSummary) {
			summaryCalls++;
			setTimeout(() => {
				if (options.summary === "error") {
					answer(fauxAssistantMessage("", { stopReason: "error", errorMessage: "400 bad request" }), usage(0));
				} else {
					const cached = options.summary === "uncached" ? usage(200_000) : usage(3_000, 200_000);
					answer(fauxAssistantMessage(SUMMARY_TEXT), cached);
				}
			}, options.summaryDelayMs ?? 1_000);
			return stream;
		}
		requests.push(messages.filter((message) => message.role === "user").map(getMessageText));
		lastRequest.current = {
			payload: { instructions: fixedPrompt, input: messages.map((message) => ({ role: message.role })) },
			provider: requestModel.provider,
			modelId: requestModel.id,
			api: requestModel.api,
			mark: captureMessageMark(messages.at(-1))!,
		};
		const finish = () =>
			setTimeout(() => answer(fauxAssistantMessage("done"), usage(tokens + (options.fixedTokens ?? 0))), 1);
		if (held) void held.then(finish);
		else finish();
		return stream;
	};

	const branch = () => sessionManager.getBranch();
	return {
		harness,
		session,
		requests,
		summaryCalls: () => summaryCalls,
		holdAnswers: () => {
			let release = () => {};
			held = new Promise((resolve) => {
				release = () => {
					held = undefined;
					resolve();
				};
			});
			return release;
		},
		entries: (customType) =>
			branch().filter((entry) => entry.type === "custom" && entry.customType === customType).length,
		compactions: () => branch().filter((entry): entry is CompactionEntry => entry.type === "compaction"),
		usage: (kind) => branch().filter((entry): entry is UsageEntry => entry.type === "usage" && entry.kind === kind),
		events: harness.events,
	};
}

async function send(run: Run, text: string): Promise<void> {
	const done = run.session.prompt(text);
	await vi.advanceTimersByTimeAsync(10);
	await done;
}

/** A long conversation that just went idle. */
async function openLong(options: Options = {}): Promise<Run> {
	const run = await open(options);
	await send(run, options.opening ?? LONG);
	for (let i = 0; i < 5; i++) await send(run, `${i} ${RECENT}`);
	return run;
}

const minutes = (count: number) => vi.advanceTimersByTimeAsync(count * MINUTE);

describe("AgentSession idle compaction", () => {
	it("prepares one summary just before the cache expires and keeps the full context for a prompt in time", async () => {
		const run = await openLong();
		await minutes(53);
		expect(run.summaryCalls()).toBe(0);
		await minutes(2);
		expect(run.summaryCalls()).toBe(1);
		expect(run.entries(IDLE_SUMMARY_ENTRY_TYPE)).toBe(1);

		// The summary request read the cache at 54 minutes, so the conversation stays cached until 114.
		await minutes(55);
		await send(run, "back in time");
		expect(run.compactions()).toHaveLength(0);
		expect(run.requests.at(-1)?.[0]).toBe(LONG);
		expect(run.requests.at(-1)?.at(-1)).toBe("back in time");
	});

	it("puts the summary in place when the next prompt comes after the cache expired", async () => {
		const run = await openLong();
		await minutes(180);
		expect(run.summaryCalls()).toBe(1);
		expect(run.compactions()).toHaveLength(0);

		await send(run, "back late");
		expect(run.summaryCalls()).toBe(1);
		const [compaction] = run.compactions();
		expect(compaction.summary).toContain("Finish the long task.");
		const details = compaction.details as { idleMs?: number; precompacted?: boolean };
		expect(details.precompacted).toBe(true);
		expect(details.idleMs).toBeGreaterThanOrEqual(180 * MINUTE);
		expect(details.idleMs).toBeLessThan(181 * MINUTE);

		const request = run.requests.at(-1)!;
		expect(request).not.toContain(LONG);
		expect(request.at(-1)).toBe("back late");
		// About 20k tokens of recent messages stay word for word, as in every other compaction.
		expect(request).toContain(`4 ${RECENT}`);
		expect(request).toContain(`2 ${RECENT}`);

		const events = run.events.filter((event) => event.type === "compaction_start" || event.type === "compaction_end");
		expect(events.map((event) => [event.type, event.reason])).toEqual([
			["compaction_start", "idle"],
			["compaction_end", "idle"],
		]);
	});

	it("counts the usage of the summary once", async () => {
		const run = await openLong();
		await minutes(180);
		expect(run.usage(IDLE_SUMMARY_USAGE_KIND)).toHaveLength(1);
		await send(run, "back late");
		expect(run.usage(IDLE_SUMMARY_USAGE_KIND)).toHaveLength(1);
		expect(run.compactions()[0].usage).toBeUndefined();
	});

	it("sends a prompt that arrives while the summary is being written with the full context", async () => {
		const run = await openLong({ summaryDelayMs: 5 * MINUTE });
		await minutes(55);
		expect(run.summaryCalls()).toBe(1);
		await send(run, "back meanwhile");
		expect(run.compactions()).toHaveLength(0);
		expect(run.requests.at(-1)?.[0]).toBe(LONG);

		// The summary still covers all but the newest messages, so the next long absence needs no other.
		await minutes(10);
		expect(run.entries(IDLE_SUMMARY_ENTRY_TYPE)).toBe(1);
		await minutes(180);
		expect(run.summaryCalls()).toBe(1);
		await send(run, "back late");
		expect(run.compactions()).toHaveLength(1);
		expect(run.requests.at(-1)).toContain("back meanwhile");
	});

	it("prepares nothing while a run is active", async () => {
		const run = await openLong();
		const release = run.holdAnswers();
		const running = run.session.prompt("long task");
		await minutes(180);
		expect(run.summaryCalls()).toBe(0);
		expect(await run.session.prepareIdleCompaction()).toBe("skipped");
		release();
		await vi.advanceTimersByTimeAsync(10);
		await running;
		expect(run.compactions()).toHaveLength(0);
	});

	it("leaves a short conversation alone", async () => {
		const run = await openLong({ opening: "x".repeat(400_000) });
		expect(run.session.idleCompactionPending).toBe(false);
		await minutes(180);
		await send(run, "back late");
		expect(run.summaryCalls()).toBe(0);
		expect(run.compactions()).toHaveLength(0);
	});

	it("leaves a conversation alone when most of the context is system prompt and tools", async () => {
		// 210k in all, 80k of it conversation: the 50k opening and 30k of recent messages.
		const run = await openLong({ opening: "x".repeat(200_000), fixedTokens: 130_000 });
		expect(run.session.idleCompactionPending).toBe(false);
		expect(await run.session.prepareIdleCompaction()).toBe("skipped");
		await minutes(180);
		await send(run, "back late");
		expect(run.summaryCalls()).toBe(0);
		expect(run.compactions()).toHaveLength(0);
	});

	it("does not compact again after every absence while large instructions keep the context big", async () => {
		// 285k: far enough from the 400k limit that the ordinary compaction prepares nothing by itself.
		const run = await openLong({ opening: "x".repeat(500_000), fixedTokens: 130_000 });
		await minutes(180);
		await send(run, "back late");
		expect(run.compactions()).toHaveLength(1);

		// Still above the minimum size, but only what was added since could be freed.
		for (let round = 0; round < 3; round++) {
			for (let i = 0; i < 2; i++) await send(run, `round ${round} ${i} ${RECENT}`);
			expect(run.session.idleCompactionPending).toBe(false);
			await minutes(180);
			await send(run, `back ${round}`);
		}
		expect(run.summaryCalls()).toBe(1);
		expect(run.compactions()).toHaveLength(1);

		for (let i = 0; i < 6; i++) await send(run, `much more ${i} ${RECENT}`);
		await minutes(180);
		await send(run, "back after much more work");
		expect(run.summaryCalls()).toBe(2);
		expect(run.compactions()).toHaveLength(2);
	});

	it("goes on with the full context when the summary failed, without trying again", async () => {
		const run = await openLong({ summary: "error" });
		await minutes(180);
		expect(run.summaryCalls()).toBe(1);
		expect(await run.session.prepareIdleCompaction()).toBe("skipped");
		expect(run.entries(FAST_COMPACTION_DIAGNOSTIC_ENTRY_TYPE)).toBe(1);
		await send(run, "back late");
		expect(run.summaryCalls()).toBe(1);
		expect(run.compactions()).toHaveLength(0);
		expect(run.requests.at(-1)?.[0]).toBe(LONG);
	});

	it("does nothing when turned off", async () => {
		const run = await openLong({ idle: false });
		await minutes(180);
		await send(run, "back late");
		expect(run.summaryCalls()).toBe(0);
		expect(run.compactions()).toHaveLength(0);
	});

	it("neither prepares nor uses a summary after being turned off", async () => {
		const run = await openLong();
		run.session.setRuntimeCompactionConfig({ idle: false });
		await minutes(58);
		expect(run.summaryCalls()).toBe(0);
		run.session.setRuntimeCompactionConfig({ idle: true });
		await minutes(1);
		expect(run.summaryCalls()).toBe(1);
		run.session.setRuntimeCompactionConfig({ idle: false });
		await minutes(180);
		await send(run, "back late");
		expect(run.compactions()).toHaveLength(0);
	});

	it("uses the summary after the process that prepared it is gone", async () => {
		const first = await openLong();
		expect(first.session.idleCompactionPending).toBe(true);
		expect(await Promise.all([first.session.prepareIdleCompaction(), minutes(1)])).toEqual([
			"ready",
			expect.anything(),
		]);
		expect(first.session.idleCompactionPending).toBe(false);
		first.session.dispose();

		const inTime = await open({ sessionManager: first.harness.sessionManager });
		await minutes(30);
		await send(inTime, "back in time");
		expect(inTime.compactions()).toHaveLength(0);

		inTime.session.dispose();
		const late = await open({ sessionManager: first.harness.sessionManager });
		await minutes(600);
		await send(late, "back late");
		expect(late.compactions()).toHaveLength(1);
		expect(late.requests[0]).not.toContain(LONG);
		expect(late.requests[0]).toContain("back in time");
		expect(late.summaryCalls()).toBe(0);
	});

	it("does not ask the host to wait once a summary is saved, and asks for a new one after much more work", async () => {
		const run = await openLong();
		await Promise.all([run.session.prepareIdleCompaction(), minutes(1)]);
		await send(run, "small follow-up");
		expect(run.session.idleCompactionPending).toBe(false);
		for (let i = 0; i < 6; i++) await send(run, `more ${i} ${RECENT}`);
		expect(run.session.idleCompactionPending).toBe(true);
		await minutes(55);
		expect(run.summaryCalls()).toBe(2);
		await minutes(120);
		await send(run, "back late");
		expect(run.requests.at(-1)).not.toContain("small follow-up");
		expect(run.requests.at(-1)).toContain(`more 5 ${RECENT}`);
	});

	it("stops preparing for a session whose summary request found no cache", async () => {
		const run = await openLong({ summary: "uncached" });
		await minutes(55);
		expect(run.summaryCalls()).toBe(1);
		for (let i = 0; i < 6; i++) await send(run, `more ${i} ${RECENT}`);
		await minutes(180);
		expect(run.summaryCalls()).toBe(1);
	});

	it("does nothing for a model whose cache lifetime is unknown", async () => {
		const run = await openLong({ promptCache: undefined });
		await minutes(600);
		await send(run, "back late");
		expect(run.summaryCalls()).toBe(0);
		expect(run.compactions()).toHaveLength(0);
	});

	it("does not summarize at full price when the computer slept past the deadline", async () => {
		const run = await openLong();
		vi.setSystemTime(Date.now() + 600 * MINUTE);
		await minutes(60);
		expect(run.summaryCalls()).toBe(0);
		await send(run, "back late");
		expect(run.summaryCalls()).toBe(0);
		expect(run.compactions()).toHaveLength(0);
	});

	it("saves the summary warmed near the threshold instead of requesting another", async () => {
		// 90% of a 280k window is not reached; 80% of the 252k line is.
		const run = await openLong({ contextWindow: 280_000 });
		await vi.advanceTimersByTimeAsync(2_000);
		const warmed = run.summaryCalls();
		expect(warmed).toBe(1);
		expect(run.entries(IDLE_SUMMARY_ENTRY_TYPE)).toBe(0);
		await minutes(55);
		expect(run.summaryCalls()).toBe(warmed);
		expect(run.entries(IDLE_SUMMARY_ENTRY_TYPE)).toBe(1);
		await minutes(120);
		await send(run, "back late");
		expect(run.compactions()).toHaveLength(1);
	});

	it("lets an extension keep the full context", async () => {
		const reasons: string[] = [];
		const run = await openLong({
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => {
						reasons.push(event.reason);
						return { cancel: true };
					});
				},
			],
		});
		await minutes(180);
		await send(run, "back late");
		expect(reasons).toEqual(["idle"]);
		expect(run.compactions()).toHaveLength(0);
		expect(run.requests.at(-1)?.[0]).toBe(LONG);
	});
});

describe("prompt cache lifetimes", () => {
	const model = (fields: Partial<Model<string>>): Model<string> => ({
		id: "m",
		name: "m",
		api: "openai-responses",
		provider: "other",
		baseUrl: "https://example.com",
		reasoning: false,
		input: ["text"],
		cost: { input: 2, output: 10, cacheRead: 0.1, cacheWrite: 2.5 },
		contextWindow: 272_000,
		maxTokens: 128_000,
		...fields,
	});
	const unbilledWrites = { input: 2, output: 10, cacheRead: 0.1, cacheWrite: 0 };

	it("takes the declared lifetime as exact", () => {
		const claude = model({ provider: "anthropic", promptCache: { short: 300, long: 3600 } });
		expect(getPromptCacheLifetime(claude, undefined)).toEqual({ hotMs: 5 * MINUTE, coldMs: 5 * MINUTE });
		expect(getPromptCacheLifetime(claude, "long")).toEqual({ hotMs: 60 * MINUTE, coldMs: 60 * MINUTE });
		expect(getPromptCacheLifetime(claude, "none")).toBeUndefined();
	});

	it("waits longer than OpenAI promises before it gives a cache up", () => {
		expect(getPromptCacheLifetime(model({ provider: "openai" }), undefined)).toEqual({
			hotMs: 30 * MINUTE,
			coldMs: 60 * MINUTE,
		});
		expect(getPromptCacheLifetime(model({ provider: "openai-codex" }), undefined)).toEqual({
			hotMs: 60 * MINUTE,
			coldMs: 120 * MINUTE,
		});
		expect(getPromptCacheLifetime(model({ provider: "openai", cost: unbilledWrites }), undefined)).toBeUndefined();
	});

	it("does not guess for other providers", () => {
		expect(getPromptCacheLifetime(model({ provider: "github-copilot" }), undefined)).toBeUndefined();
		expect(getPromptCacheLifetime(model({ provider: "deepseek", cost: unbilledWrites }), undefined)).toBeUndefined();
	});

	it("checks a five-minute cache right after the refresh that cache warming sends at 270 s", () => {
		expect(getIdleSummaryDelayMs({ hotMs: 5 * MINUTE, coldMs: 5 * MINUTE })).toBe(280_000);
		expect(getIdleSummaryDelayMs({ hotMs: 30 * MINUTE, coldMs: 60 * MINUTE })).toBe(27 * MINUTE);
		expect(getIdleSummaryDelayMs({ hotMs: 60 * MINUTE, coldMs: 60 * MINUTE })).toBe(54 * MINUTE);
	});
});
