import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, CacheRetention, Model, Usage } from "@earendil-works/pi-ai";
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai/compat";
import { describe, expect, it, vi } from "vitest";
import { AuthStorage } from "../src/core/auth-storage.ts";
import { supportsCodexUltrafast, ultrafastModels } from "../src/core/codex-ultrafast.ts";
import type { ModelRuntime } from "../src/core/model-runtime.ts";
import {
	ANTHROPIC_SEARCH_TOOL,
	CODEX_SEARCH_TOOL,
	DISPLAY_REJECTED_RETRY_HINT,
	FAST_SERVICE_TIER,
	fastModeSupported,
	PARALLEL_REJECTED_RETRY_HINT,
	PROGRESS_UPDATES_BETA,
	ProviderProtocolController,
	readEnvProviderProtocolConfig,
} from "../src/core/provider-protocol.ts";
import { createInMemoryModelRegistry, getModelRuntime } from "./model-runtime-test-utils.ts";

function makeUsage(input: number, output = 10, cacheWrite = 0): Usage {
	return {
		input,
		output,
		cacheRead: 0,
		cacheWrite,
		totalTokens: input + output + cacheWrite,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function makeModel(overrides: Partial<Model<any>>): Model<any> {
	return {
		id: "model",
		name: "Model",
		api: "openai-completions",
		provider: "fixture",
		baseUrl: "https://example.invalid",
		reasoning: true,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 200_000,
		maxTokens: 16_000,
		...overrides,
	};
}

function makeAssistant(overrides: Partial<AssistantMessage> = {}): AssistantMessage {
	return {
		role: "assistant",
		api: "openai-completions",
		provider: "fixture",
		model: "model",
		stopReason: "stop",
		content: [{ type: "text", text: "ok" }],
		usage: makeUsage(100, 20),
		timestamp: 1000,
		...overrides,
	};
}

describe("ProviderProtocolController", () => {
	it("parses PI_PROVIDER_* environment configuration", () => {
		const cfg = readEnvProviderProtocolConfig({
			PI_PROVIDER_DIAGNOSTICS: "1",
			PI_PROVIDER_PARALLEL_TOOL_CALLS: "true",
			PI_PROVIDER_FAST_MODE: "1",
			PI_PROVIDER_THINKING_DISPLAY: "updates",
			PI_PROVIDER_NATIVE_WEB_SEARCH: "1",
			PI_PROVIDER_CACHE_POLICY: "auto",
		});
		expect(cfg).toEqual({
			diagnostics: true,
			parallelToolCalls: true,
			fastMode: true,
			thinkingDisplay: "updates",
			nativeWebSearch: true,
			cacheRetentionPolicy: "auto",
		});
	});

	it("applies auto long cache retention only for Anthropic OAuth when not explicitly overridden", () => {
		const anthropicModel = makeModel({ provider: "anthropic", api: "anthropic-messages", id: "claude-opus-5-5" });
		const openaiModel = makeModel({ provider: "openai", api: "openai-responses", id: "gpt-6-sol" });

		const ctrlOAuth = new ProviderProtocolController(
			{ cacheRetentionPolicy: "auto" },
			{ isOAuth: (provider) => provider === "anthropic" },
			false,
		);
		expect(ctrlOAuth.resolveCacheRetention(anthropicModel)).toBe("long");
		expect(ctrlOAuth.resolveCacheRetention(anthropicModel, "none")).toBeUndefined();
		expect(ctrlOAuth.resolveCacheRetention(openaiModel)).toBeUndefined();

		const ctrlExplicitEnv = new ProviderProtocolController(
			{ cacheRetentionPolicy: "auto" },
			{ isOAuth: () => true },
			true,
		);
		expect(ctrlExplicitEnv.resolveCacheRetention(anthropicModel)).toBeUndefined();

		const ctrlApiKey = new ProviderProtocolController(
			{ cacheRetentionPolicy: "auto" },
			{ isOAuth: () => false },
			false,
		);
		expect(ctrlApiKey.resolveCacheRetention(anthropicModel)).toBeUndefined();
	});

	it("injects fast service_tier on supported Codex models and obeys runtime toggles", () => {
		const codexModel = makeModel({ provider: "openai-codex", api: "openai-codex-responses", id: "gpt-6-sol" });
		expect(fastModeSupported(codexModel)).toBe(true);
		expect(fastModeSupported(makeModel({ provider: "openai", api: "openai-responses", id: "gpt-6-sol" }))).toBe(
			false,
		);

		const ctrl = new ProviderProtocolController({ fastMode: true }, { isOAuth: () => false }, false);
		expect(ctrl.transformPayload({ model: "gpt-6-sol" }, codexModel)).toEqual({
			model: "gpt-6-sol",
			service_tier: FAST_SERVICE_TIER,
		});
		ctrl.setConfig({ fastMode: false });
		expect(ctrl.transformPayload({ model: "gpt-6-sol" }, codexModel)).toEqual({ model: "gpt-6-sol" });
	});

	it("only requests Ultrafast for the matching OAuth model advertised by the account", async () => {
		const model = makeModel({
			provider: "openai-codex",
			api: "openai-codex-responses",
			id: "gpt-6.2-sol",
			baseUrl: "https://chatgpt.com/backend-api",
		});
		const config = readEnvProviderProtocolConfig({ PI_PROVIDER_FAST_MODE: "ultrafast" });
		const ctrl = new ProviderProtocolController(config, { isOAuth: () => true });
		const body = { model: model.id };
		expect(ctrl.transformPayload(body, model)).toEqual(body);
		expect(ctrl.transformPayload({ model: "other" }, model, true)).toEqual({ model: "other" });
		expect(
			ultrafastModels({
				models: [
					{ slug: "older", additional_speed_tiers: ["ultrafast"] },
					{ slug: "fast", service_tiers: [{ id: "fast" }] },
				],
			}),
		).toEqual(new Set(["older"]));
		let account = "first";
		const runtime = {
			isUsingOAuth: () => true,
			getAuth: async () => ({
				auth: {
					apiKey: `test.${Buffer.from(JSON.stringify({ "https://api.openai.com/auth": { chatgpt_account_id: account } })).toString("base64url")}.test`,
				},
			}),
		} as unknown as ModelRuntime;
		const fetchCatalog = vi.fn(async () =>
			Response.json({
				models: account === "first" ? [{ slug: model.id, service_tiers: [{ id: "ultrafast" }] }] : [],
			}),
		);
		vi.stubGlobal("fetch", fetchCatalog);
		vi.stubEnv("PI_OFFLINE", undefined);
		try {
			expect(
				await supportsCodexUltrafast(runtime, { ...model, baseUrl: "https://chatgpt.com.example.org/backend-api" }),
			).toBe(false);
			expect(
				await supportsCodexUltrafast({ ...runtime, isUsingOAuth: () => false } as unknown as ModelRuntime, model),
			).toBe(false);
			expect(fetchCatalog).not.toHaveBeenCalled();
			const supported = await supportsCodexUltrafast(runtime, model);
			expect(ctrl.transformPayload(body, model, supported)).toEqual({ ...body, service_tier: "ultrafast" });
			expect(await supportsCodexUltrafast(runtime, { ...model, id: "gpt-6.3-astra" })).toBe(false);
			expect(fetchCatalog).toHaveBeenCalledTimes(1);
			account = "second";
			expect(await supportsCodexUltrafast(runtime, model)).toBe(false);
			expect(fetchCatalog).toHaveBeenCalledTimes(2);
			ctrl.setConfig({ fastMode: true });
			expect(ctrl.transformPayload(body, model, true)).toEqual({ ...body, service_tier: "priority" });
		} finally {
			vi.unstubAllGlobals();
			vi.unstubAllEnvs();
		}
	});

	it("injects parallel_tool_calls and disables endpoint after rejection", () => {
		const model = makeModel({ api: "openai-completions", id: "compat-1" });
		const ctrl = new ProviderProtocolController({ parallelToolCalls: true }, { isOAuth: () => false }, false);

		const first = ctrl.transformPayload(
			{ tools: [{ type: "function", function: { name: "read" } }] },
			model,
		) as Record<string, unknown>;
		expect(first.parallel_tool_calls).toBe(true);

		const errMsg = ctrl.onMessageEnd(
			makeAssistant({ stopReason: "error", errorMessage: "400 Unrecognized parameter: parallel_tool_calls" }),
		);
		expect(errMsg?.role === "assistant" && errMsg.errorMessage).toContain(PARALLEL_REJECTED_RETRY_HINT);

		const second = ctrl.transformPayload(
			{ tools: [{ type: "function", function: { name: "read" } }] },
			model,
		) as Record<string, unknown>;
		expect("parallel_tool_calls" in second).toBe(false);
	});

	it("injects Anthropic progress updates with two-strike circuit breaker", () => {
		const model = makeModel({ provider: "anthropic", api: "anthropic-messages", id: "claude-opus-5-5" });
		const ctrl = new ProviderProtocolController({ thinkingDisplay: "updates" }, { isOAuth: () => true }, false);

		const p1 = ctrl.transformPayload({ thinking: { type: "adaptive", display: "summarized" } }, model) as Record<
			string,
			unknown
		>;
		expect((p1.thinking as Record<string, unknown>).display).toBe("updates");
		expect(p1.betas).toEqual([PROGRESS_UPDATES_BETA]);

		const r1 = ctrl.onMessageEnd(
			makeAssistant({
				stopReason: "error",
				errorMessage: '400 invalid_request: thinking.display unsupported "updates"',
			}),
		);
		expect(r1?.role === "assistant" && r1.errorMessage).toContain(DISPLAY_REJECTED_RETRY_HINT);

		const p2 = ctrl.transformPayload({ thinking: { type: "adaptive", display: "summarized" } }, model) as Record<
			string,
			unknown
		>;
		expect((p2.thinking as Record<string, unknown>).display).toBe("summarized");

		const p3 = ctrl.transformPayload({ thinking: { type: "adaptive", display: "summarized" } }, model) as Record<
			string,
			unknown
		>;
		expect((p3.thinking as Record<string, unknown>).display).toBe("updates");
		ctrl.onMessageEnd(
			makeAssistant({
				stopReason: "error",
				errorMessage: '400 invalid_request: thinking.display unsupported "updates"',
			}),
		);

		const p4 = ctrl.transformPayload({ thinking: { type: "adaptive", display: "summarized" } }, model) as Record<
			string,
			unknown
		>;
		expect((p4.thinking as Record<string, unknown>).display).toBe("summarized");
		const p5 = ctrl.transformPayload({ thinking: { type: "adaptive", display: "summarized" } }, model) as Record<
			string,
			unknown
		>;
		expect((p5.thinking as Record<string, unknown>).display).toBe("summarized");
	});

	it("swaps local web_search for native provider search, tracks citations, calibrates usage, and reinjects context", () => {
		const anthropicModel = makeModel({ provider: "anthropic", api: "anthropic-messages", id: "claude-opus-5-5" });
		const codexModel = makeModel({ provider: "openai-codex", api: "openai-codex-responses", id: "gpt-6-sol" });
		const ctrl = new ProviderProtocolController({ nativeWebSearch: true }, { isOAuth: () => true }, false);

		const codexPayload = ctrl.transformPayload(
			{
				tools: [
					{ type: "function", name: "web_search" },
					{ type: "function", name: "read" },
				],
			},
			codexModel,
		) as { tools: Array<Record<string, unknown>> };
		expect(codexPayload.tools).toEqual([{ type: "function", name: "read" }, CODEX_SEARCH_TOOL]);

		const anthPayload = ctrl.transformPayload(
			{ tools: [{ name: "web_search" }, { name: "read" }] },
			anthropicModel,
		) as { tools: Array<Record<string, unknown>> };
		expect(anthPayload.tools).toEqual([{ name: "read" }, ANTHROPIC_SEARCH_TOOL]);

		ctrl.onProviderStreamEvent(
			{
				type: "message_start",
				message: { usage: { input_tokens: 1000, cache_read_input_tokens: 0, cache_creation_input_tokens: 100 } },
			},
			anthropicModel,
		);
		ctrl.onProviderStreamEvent(
			{
				type: "content_block_start",
				index: 0,
				content_block: { type: "server_tool_use", name: "web_search", input: { query: "pi agent" } },
			},
			anthropicModel,
		);
		ctrl.onProviderStreamEvent(
			{
				type: "content_block_start",
				index: 1,
				content_block: {
					type: "web_search_tool_result",
					content: [{ title: "Pi Docs", url: "https://example.com/pi" }],
				},
			},
			anthropicModel,
		);
		ctrl.onProviderStreamEvent(
			{ type: "content_block_start", index: 2, content_block: { type: "text", text: "" } },
			anthropicModel,
		);
		ctrl.onProviderStreamEvent(
			{
				type: "content_block_delta",
				index: 2,
				delta: {
					type: "citations_delta",
					citation: { title: "Pi Docs", url: "https://example.com/pi", cited_text: "native rpc" },
				},
			},
			anthropicModel,
		);

		const finalMsg = ctrl.onMessageEnd(
			makeAssistant({
				api: "anthropic-messages",
				provider: "anthropic",
				model: "claude-opus-5-5",
				content: [{ type: "text", text: "See docs." }],
				usage: { ...makeUsage(5000, 40, 300), totalTokens: 6000 },
			}),
		) as AssistantMessage & { yanWebSearch?: { queries?: string[] } };

		expect(finalMsg).toBeDefined();
		expect(finalMsg.yanWebSearch?.queries).toEqual(["pi agent"]);
		expect((finalMsg.content[0] as { text: string }).text).toContain("[example.com](https://example.com/pi)");
		expect(finalMsg.usage.totalTokens).toBe(1340);

		const withHistory = ctrl.transformContext([
			finalMsg as AgentMessage,
			{ role: "user", content: "follow up", timestamp: 2000 },
		]);
		expect(withHistory).toHaveLength(2);
		const nextUser = withHistory[1] as { content: Array<{ text: string }> };
		expect(nextUser.content[0].text).toContain("Queries: pi agent");
	});

	it("records HTTP >= 400 and stream error diagnostics without leaking secrets", () => {
		const entries: Array<Record<string, unknown>> = [];
		const logs: string[] = [];
		const model = makeModel({ provider: "openai", api: "openai-responses", id: "gpt-6" });
		const ctrl = new ProviderProtocolController(
			{ diagnostics: true },
			{
				isOAuth: () => false,
				appendDiagnosticEntry: (detail) => entries.push(detail),
				logDiagnostic: (line) => logs.push(line),
			},
			false,
		);
		ctrl.transformPayload({}, model);
		ctrl.onResponse({ status: 500, headers: { "x-request-id": "req_123", "cf-ray": "ray_456" } }, model);
		expect(entries).toHaveLength(1);
		expect(entries[0]).toMatchObject({
			provider: "openai",
			api: "openai-responses",
			model: "gpt-6",
			event: "http_error",
			status: 500,
			requestId: "req_123",
			traceId: "ray_456",
		});
		expect(logs[0]).toContain("[Inkstone/provider-error]");
	});

	it("applies default cacheRetention resolver in ModelRuntime.streamSimple while letting explicit options win", async () => {
		const auth = AuthStorage.inMemory({
			anthropic: {
				type: "oauth",
				access: "token",
				refresh: "refresh",
				expires: Date.now() + 3600_000,
			},
		});
		const registry = await createInMemoryModelRegistry(auth);
		const runtime = getModelRuntime(registry);
		const seen: Array<CacheRetention | undefined> = [];
		const haiku = makeModel({ provider: "anthropic", api: "anthropic-messages", id: "claude-haiku-5-5" });
		runtime.registerProvider("anthropic", {
			baseUrl: "https://example.invalid",
			api: "anthropic-messages",
			models: [
				{
					id: haiku.id,
					name: haiku.name,
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 200_000,
					maxTokens: 8192,
				},
			],
			streamSimple: (_model, _context, options) => {
				seen.push(options?.cacheRetention);
				const stream = createAssistantMessageEventStream();
				queueMicrotask(() => {
					const msg = makeAssistant({ api: "anthropic-messages", provider: "anthropic", model: haiku.id });
					stream.push({ type: "done", reason: "stop", message: msg });
				});
				return stream;
			},
		});

		const ctrl = new ProviderProtocolController(
			{ cacheRetentionPolicy: "auto" },
			{ isOAuth: (provider) => runtime.isUsingOAuth(provider) },
			false,
		);
		runtime.setDefaultCacheRetentionResolver((model, explicit) => ctrl.resolveCacheRetention(model, explicit));

		const target = runtime.getModel("anthropic", "claude-haiku-5-5");
		expect(target).toBeDefined();
		const context = { messages: [{ role: "user" as const, content: "hi", timestamp: 1 }] };

		await runtime.completeSimple(target!, context);
		await runtime.completeSimple(target!, context, { cacheRetention: "none" });
		expect(seen).toEqual(["long", "none"]);
	});
});
