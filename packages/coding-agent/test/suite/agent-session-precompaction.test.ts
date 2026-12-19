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
import { type CapturedProviderRequest, captureMessageMark } from "../../src/core/compaction/fast-compaction.ts";
import { estimateTokens } from "../../src/core/compaction/index.ts";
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
}

interface Run {
	harness: Harness;
	summaryCalls: () => number;
	compactions: () => Array<{ ms: number; precompacted: boolean }>;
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
		settings: { compaction: COMPACTION_SETTINGS },
		tools: [workTool],
	});
	harnesses.push(harness);
	const model: Model<string> = { ...harness.getModel(), api: "openai-responses" };
	harness.session.agent.state.model = model;
	const lastRequest: { current?: CapturedProviderRequest } = {};
	(harness.session as unknown as { _lastProviderRequestRef: typeof lastRequest })._lastProviderRequestRef =
		lastRequest;

	let toolCallsLeft = 0;
	let summaryCalls = 0;
	harness.session.agent.streamFunction = (requestModel, context) => {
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
		if (event.type === "compaction_start") startedAt = Date.now();
		if (event.type === "compaction_end" && event.result) {
			const details = event.result.details as { precompacted?: boolean } | undefined;
			compactions.push({ ms: Date.now() - startedAt, precompacted: details?.precompacted === true });
		}
	});

	for (const [index, toolCalls] of scenario.runs.entries()) {
		toolCallsLeft = toolCalls;
		await harness.session.prompt(index === 0 ? `start long task ${"p".repeat(scenario.promptChars)}` : "keep going");
	}
	return { harness, summaryCalls: () => summaryCalls, compactions: () => compactions };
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
});
