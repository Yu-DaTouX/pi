import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, CacheRetention, Model } from "@earendil-works/pi-ai";

export type CacheRetentionPolicy = "default" | "auto";
export type ThinkingDisplayMode = "summarized" | "updates";

export interface ProviderProtocolConfig {
	diagnostics?: boolean;
	parallelToolCalls?: boolean;
	fastMode?: boolean | "ultrafast";
	thinkingDisplay?: ThinkingDisplayMode;
	nativeWebSearch?: boolean;
	cacheRetentionPolicy?: CacheRetentionPolicy;
}

export const FAST_SERVICE_TIER = "priority";
export const FAST_CODEX_MODEL = /^gpt-6(?:\.\d+)?-(?:sol|terra|astra|luna)(?:$|-)/;

export const PARALLEL_APIS = new Set(["openai-responses", "azure-openai-responses", "openai-completions"]);
export const PARALLEL_REJECTED_RETRY_HINT =
	"Inkstone: this endpoint rejected parallel_tool_calls; you can retry your request without it.";

export const PROGRESS_UPDATES_BETA = "thinking-display-updates-2026-08-18";
export const PROGRESS_UPDATE_MODEL =
	/claude-(?:(?:opus|sonnet)-5[-.]5|(?:fable|mythos)-5[-.][12](?![0-9])|fable-5(?![-.][0-9]{1,2}(?![0-9])))/i;
export const DISPLAY_REJECTED_RETRY_HINT =
	'Inkstone: this endpoint rejected thinking display "updates"; you can retry your request with summarized thinking.';

const LOCAL_SEARCH_TOOL = "web_search";
export const ANTHROPIC_SEARCH_TOOL = { type: "web_search_20250305", name: "web_search", max_uses: 5 } as const;
export const CODEX_SEARCH_TOOL = { type: "web_search" } as const;

const PARALLEL_BAD_REQUEST = /\b(?:400|422)\b|invalid_request|bad request/i;
const PARALLEL_UNKNOWN_FIELD =
	/unknown|unrecognized|extra (?:inputs|fields)|not permitted|not allowed|unsupported|not supported|invalid (?:parameter|field|argument)/i;

const DISPLAY_BAD_REQUEST =
	/\b(?:400|422)\b|invalid_request|bad request|unsupported|unknown|unrecognized|not permitted|extra inputs/i;
const DISPLAY_FIELD = /display|updates|anthropic-beta|\bbetas?\b/i;

const CITE_LINKS_PER_BLOCK = 3;
const SEARCH_RECORD_FIELD = "yanWebSearch";
const SEARCH_MAX_ITEMS = 12;

function parseEnvBool(raw: string | undefined): boolean | undefined {
	const value = raw?.trim().toLowerCase();
	if (value === "1" || value === "true") return true;
	if (value === "0" || value === "false") return false;
	return undefined;
}

export function readEnvProviderProtocolConfig(env: NodeJS.ProcessEnv = process.env): ProviderProtocolConfig {
	const config: ProviderProtocolConfig = {};
	const diagnostics = parseEnvBool(env.PI_PROVIDER_DIAGNOSTICS);
	if (diagnostics !== undefined) config.diagnostics = diagnostics;
	const parallelToolCalls = parseEnvBool(env.PI_PROVIDER_PARALLEL_TOOL_CALLS);
	if (parallelToolCalls !== undefined) config.parallelToolCalls = parallelToolCalls;
	const fastMode = env.PI_PROVIDER_FAST_MODE === "ultrafast" ? "ultrafast" : parseEnvBool(env.PI_PROVIDER_FAST_MODE);
	if (fastMode !== undefined) config.fastMode = fastMode;
	const thinkingDisplay = env.PI_PROVIDER_THINKING_DISPLAY?.trim();
	if (thinkingDisplay === "updates" || thinkingDisplay === "summarized") {
		config.thinkingDisplay = thinkingDisplay;
	}
	const nativeWebSearch = parseEnvBool(env.PI_PROVIDER_NATIVE_WEB_SEARCH);
	if (nativeWebSearch !== undefined) config.nativeWebSearch = nativeWebSearch;
	const cachePolicy = env.PI_PROVIDER_CACHE_POLICY?.trim();
	if (cachePolicy === "auto" || cachePolicy === "default") {
		config.cacheRetentionPolicy = cachePolicy;
	}
	return config;
}

export function wantsAutoLongCache(
	model: Pick<Model<any>, "provider" | "api"> | null | undefined,
	isAnthropicOAuth: boolean,
): boolean {
	return model?.provider === "anthropic" && model?.api === "anthropic-messages" && isAnthropicOAuth;
}

export function fastModeSupported(model: Pick<Model<any>, "provider" | "api" | "id"> | null | undefined): boolean {
	return (
		model?.provider === "openai-codex" &&
		model?.api === "openai-codex-responses" &&
		FAST_CODEX_MODEL.test(String(model?.id ?? ""))
	);
}

export function withFastServiceTier(
	payload: unknown,
	tier: "priority" | "ultrafast" = FAST_SERVICE_TIER,
): Record<string, unknown> | undefined {
	if (!payload || typeof payload !== "object" || Array.isArray(payload)) return undefined;
	const record = payload as Record<string, unknown>;
	if (record.service_tier === tier) return undefined;
	return { ...record, service_tier: tier };
}

export function isParallelRejection(message: AgentMessage | null | undefined): boolean {
	if (!message || message.role !== "assistant" || message.stopReason !== "error") return false;
	const text = String(message.errorMessage ?? "");
	return /parallel/i.test(text) || (PARALLEL_BAD_REQUEST.test(text) && PARALLEL_UNKNOWN_FIELD.test(text));
}

export function withParallelToolCalls(
	payload: unknown,
	model: Pick<Model<any>, "api"> | null | undefined,
): Record<string, unknown> | undefined {
	if (!model || !PARALLEL_APIS.has(model.api) || !payload || typeof payload !== "object" || Array.isArray(payload)) {
		return undefined;
	}
	const record = payload as Record<string, unknown>;
	if (!Array.isArray(record.tools) || record.tools.length === 0 || "parallel_tool_calls" in record) return undefined;
	return { ...record, parallel_tool_calls: true };
}

export function isProgressUpdateModel(model: Pick<Model<any>, "api" | "id"> | null | undefined): boolean {
	return model?.api === "anthropic-messages" && typeof model.id === "string" && PROGRESS_UPDATE_MODEL.test(model.id);
}

export function isDisplayRejection(message: AgentMessage | null | undefined): boolean {
	if (!message || message.role !== "assistant" || message.stopReason !== "error") return false;
	const text = String(message.errorMessage ?? "");
	return DISPLAY_BAD_REQUEST.test(text) && DISPLAY_FIELD.test(text);
}

export function withProgressUpdates(payload: Record<string, unknown>): Record<string, unknown> {
	const betas = Array.isArray(payload.betas) ? (payload.betas as unknown[]) : [];
	const thinking =
		payload.thinking && typeof payload.thinking === "object" && !Array.isArray(payload.thinking)
			? (payload.thinking as Record<string, unknown>)
			: {};
	return {
		...payload,
		thinking: { ...thinking, display: "updates" },
		betas: betas.includes(PROGRESS_UPDATES_BETA) ? betas : [...betas, PROGRESS_UPDATES_BETA],
	};
}

export type NativeSearchKind = "anthropic" | "codex" | null;

export function nativeSearchKind(
	model: Pick<Model<any>, "provider" | "api"> | null | undefined,
	isAnthropicOAuth: boolean,
): NativeSearchKind {
	if (model?.provider === "anthropic" && model?.api === "anthropic-messages" && isAnthropicOAuth) return "anthropic";
	if (model?.provider === "openai-codex" && model?.api === "openai-codex-responses") return "codex";
	return null;
}

function isLocalSearchTool(tool: unknown): boolean {
	if (!tool || typeof tool !== "object") return false;
	const rec = tool as { name?: unknown; type?: unknown };
	return (
		rec.name === LOCAL_SEARCH_TOOL && (rec.type === undefined || rec.type === "function" || rec.type === "custom")
	);
}

function swapSearchTools(tools: unknown[], nativeTool: { readonly type: string }): unknown[] | null {
	if (
		tools.some((tool) => tool && typeof tool === "object" && (tool as { type?: unknown }).type === nativeTool.type)
	) {
		return null;
	}
	return [...tools.filter((tool) => !isLocalSearchTool(tool)), nativeTool];
}

export function withNativeSearch(payload: unknown, kind: NativeSearchKind): Record<string, unknown> | undefined {
	if (!kind || !payload || typeof payload !== "object" || Array.isArray(payload)) return undefined;
	const record = payload as Record<string, unknown>;
	const nativeTool = kind === "anthropic" ? ANTHROPIC_SEARCH_TOOL : CODEX_SEARCH_TOOL;
	if (Array.isArray(record.tools)) {
		const tools = swapSearchTools(record.tools, nativeTool);
		return tools ? { ...record, tools } : undefined;
	}
	if (kind !== "codex" || !Array.isArray(record.input)) return undefined;
	const inputItems = record.input as Array<Record<string, unknown> | null | undefined>;
	const at = inputItems.findIndex((item) => item?.type === "additional_tools" && Array.isArray(item.tools));
	if (at < 0) return undefined;
	const nextInput = record.input.slice();
	const target = inputItems[at]!;
	nextInput[at] = {
		...target,
		tools: (target.tools as unknown[]).filter((tool) => !isLocalSearchTool(tool)),
	};
	return { ...record, input: nextInput, tools: [nativeTool] };
}

function hostOf(url: string): string {
	try {
		return new URL(url).hostname.replace(/^www\./, "");
	} catch {
		return "";
	}
}

export interface SearchTextBlockCitation {
	index: number;
	urls: string[];
}

export interface SearchFirstUsage {
	input: number;
	cacheRead: number;
	cacheWrite: number;
}

export interface WebSearchRecord {
	queries?: string[];
	opened?: string[];
	results?: Array<{ title: string; url: string }>;
	cited?: Array<{ title: string; url: string; text?: string }>;
	errors?: string[];
}

export function withCitationLinks(
	message: AssistantMessage,
	blocks: readonly SearchTextBlockCitation[] | undefined,
): AssistantMessage | undefined {
	const content = message?.content;
	if (!Array.isArray(content) || !Array.isArray(blocks) || !blocks.some((block) => block.urls.length > 0)) {
		return undefined;
	}
	const texts = content.filter((block) => block?.type === "text");
	if (texts.length !== blocks.length) return undefined;
	let at = 0;
	const next = content.map((block) => {
		if (block?.type !== "text") return block;
		const urls: string[] = blocks[at++].urls;
		if (!urls.length || typeof block.text !== "string") return block;
		const links = urls.map((url: string) => `[${hostOf(url) || url}](${url})`).join(" ");
		const body = block.text.trimEnd();
		return { ...block, text: `${body} ${links}${block.text.slice(body.length)}` };
	});
	return { ...message, content: next };
}

export function joinCitedText(message: AssistantMessage): AssistantMessage | undefined {
	const content = message?.content;
	if (!Array.isArray(content)) return undefined;
	const merged: AssistantMessage["content"] = [];
	for (const block of content) {
		const last = merged.at(-1);
		if (block?.type === "text" && last?.type === "text") {
			merged[merged.length - 1] = { ...last, text: `${last.text ?? ""}${block.text ?? ""}` };
		} else {
			merged.push(block);
		}
	}
	return merged.length === content.length ? undefined : { ...message, content: merged };
}

function clipSearchText(value: unknown, limit: number): string {
	const text = String(value ?? "")
		.replace(/\s+/g, " ")
		.trim();
	return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
}

export interface SearchCollector {
	observe(data: unknown): void;
	textCitations(): SearchTextBlockCitation[];
	firstUsage(): SearchFirstUsage | null;
	record(): WebSearchRecord | null;
}

export function createSearchCollector(): SearchCollector {
	const queries: string[] = [];
	const opened: string[] = [];
	const results: Array<{ title: string; url: string }> = [];
	const cited: Array<{ title: string; url: string; text?: string }> = [];
	const errors: string[] = [];
	const pendingQuery = new Map<number, string>();
	const textBlocks: SearchTextBlockCitation[] = [];
	let firstUsage: SearchFirstUsage | null = null;

	const addUnique = <T>(list: T[], item: T, key: (v: T) => string) => {
		if (list.length < SEARCH_MAX_ITEMS && !list.some((existing) => key(existing) === key(item))) {
			list.push(item);
		}
	};
	const addQuery = (query: unknown) => {
		const text = clipSearchText(query, 200);
		if (text) addUnique(queries, text, (value) => value);
	};
	const addResult = (item: unknown) => {
		if (!item || typeof item !== "object") return;
		const rec = item as { url?: unknown; title?: unknown };
		if (typeof rec.url === "string" && rec.url) {
			addUnique(results, { title: clipSearchText(rec.title, 160), url: rec.url }, (value) => value.url);
		}
	};
	const addCitation = (item: unknown) => {
		if (!item || typeof item !== "object") return;
		const rec = item as { url?: unknown; title?: unknown; cited_text?: unknown };
		if (typeof rec.url === "string" && rec.url) {
			const entry = {
				title: clipSearchText(rec.title, 160),
				url: rec.url,
				...(rec.cited_text ? { text: clipSearchText(rec.cited_text, 240) } : {}),
			};
			addUnique(cited, entry, (value) => `${value.url}\u0000${value.text ?? ""}`);
		}
	};

	return {
		observe(rawData: unknown) {
			if (!rawData || typeof rawData !== "object") return;
			const data = rawData as Record<string, unknown>;
			if (data.type === "message_start" && !firstUsage) {
				const msg = data.message as { usage?: Record<string, unknown> } | undefined;
				const usage = msg?.usage;
				if (usage && typeof usage === "object") {
					firstUsage = {
						input: Number(usage.input_tokens) || 0,
						cacheRead: Number(usage.cache_read_input_tokens) || 0,
						cacheWrite: Number(usage.cache_creation_input_tokens) || 0,
					};
				}
			}
			if (data.type === "content_block_start") {
				const index = Number(data.index);
				const block = data.content_block as Record<string, unknown> | undefined;
				if (block?.type === "text") {
					textBlocks.push({ index, urls: [] });
				} else if (block?.type === "server_tool_use" && block.name === "web_search") {
					pendingQuery.set(index, "");
					const input = block.input as { query?: unknown } | undefined;
					if (input?.query) addQuery(input.query);
				} else if (block?.type === "web_search_tool_result") {
					if (Array.isArray(block.content)) {
						for (const item of block.content) addResult(item);
					} else if (
						block.content &&
						typeof block.content === "object" &&
						"error_code" in block.content &&
						(block.content as { error_code?: unknown }).error_code
					) {
						errors.push(String((block.content as { error_code: unknown }).error_code));
					}
				}
				return;
			}
			if (data.type === "content_block_delta") {
				const index = Number(data.index);
				const delta = data.delta as Record<string, unknown> | undefined;
				if (delta?.type === "input_json_delta" && pendingQuery.has(index)) {
					pendingQuery.set(index, (pendingQuery.get(index) ?? "") + String(delta.partial_json ?? ""));
				} else if (delta?.type === "citations_delta") {
					addCitation(delta.citation);
					const citation = delta.citation as { url?: unknown } | undefined;
					const url = citation?.url;
					let target: SearchTextBlockCitation | undefined;
					for (let i = textBlocks.length - 1; i >= 0; i--) {
						if (textBlocks[i].index === index) {
							target = textBlocks[i];
							break;
						}
					}
					if (
						typeof url === "string" &&
						url &&
						target &&
						target.urls.length < CITE_LINKS_PER_BLOCK &&
						!target.urls.includes(url)
					) {
						target.urls.push(url);
					}
				}
				return;
			}
			if (data.type === "content_block_stop") {
				const index = Number(data.index);
				if (pendingQuery.has(index)) {
					try {
						const parsed = JSON.parse(pendingQuery.get(index) || "{}") as { query?: unknown };
						addQuery(parsed.query);
					} catch {
						// Ignore malformed partial json
					}
					pendingQuery.delete(index);
				}
				return;
			}
			if (data.type === "response.output_item.done") {
				const item = data.item as Record<string, unknown> | undefined;
				if (item?.type === "web_search_call") {
					const action = (item.action && typeof item.action === "object" ? item.action : {}) as Record<
						string,
						unknown
					>;
					if (action.type === "search") {
						const list =
							Array.isArray(action.queries) && action.queries.length > 0 ? action.queries : [action.query];
						for (const q of list) addQuery(q);
					} else if (typeof action.url === "string") {
						addUnique(opened, action.url, (value) => value);
					}
					if (Array.isArray(action.sources)) {
						for (const src of action.sources) addResult(src);
					}
				}
				return;
			}
			if (data.type === "response.output_text.annotation.added") {
				const annotation = data.annotation as { type?: unknown } | undefined;
				if (annotation?.type === "url_citation") {
					addCitation(annotation);
				}
			}
		},
		textCitations: () => textBlocks,
		firstUsage: () => firstUsage,
		record() {
			if (!queries.length && !opened.length && !results.length && !cited.length && !errors.length) return null;
			return {
				...(queries.length ? { queries } : {}),
				...(opened.length ? { opened } : {}),
				...(results.length ? { results } : {}),
				...(cited.length ? { cited } : {}),
				...(errors.length ? { errors } : {}),
			};
		},
	};
}

export function withContextUsage(
	message: AssistantMessage,
	first: SearchFirstUsage | null,
	searched: boolean,
): AssistantMessage {
	const usage = message?.usage;
	if (!searched || !first || !usage) return message;
	const prompt = first.input + first.cacheRead + first.cacheWrite;
	const output = Number(usage.output) || 0;
	const results = Math.max(0, (Number(usage.cacheWrite) || 0) - first.cacheWrite);
	const total = prompt + results + output;
	if (!(Number(usage.totalTokens) > total)) return message;
	return { ...message, usage: { ...usage, totalTokens: total } };
}

export function searchRecordText(record: WebSearchRecord): string {
	const lines = [
		"[Inkstone note: server-side web search ran during the previous assistant reply. The provider does not keep raw search results in history; this is the summary Inkstone recorded.]",
	];
	if (record.queries?.length) lines.push(`Queries: ${record.queries.join(" | ")}`);
	if (record.opened?.length) lines.push(`Opened pages: ${record.opened.join(" | ")}`);
	if (record.results?.length) {
		lines.push("Results:", ...record.results.map((item) => `- ${item.title} — ${item.url}`));
	}
	if (record.cited?.length) {
		lines.push(
			"Cited:",
			...record.cited.map(
				(item) => `- ${item.text ? `"${item.text}" ` : ""}${item.title ? `(${item.title}) ` : ""}${item.url}`,
			),
		);
	}
	if (record.errors?.length) lines.push(`Search errors: ${record.errors.join(", ")}`);
	return lines.join("\n");
}

function appendNoteToMessage(
	message: AgentMessage,
	note: { type: "text"; text: string },
	first: boolean,
): AgentMessage {
	const rec = message as unknown as Record<string, unknown>;
	const raw = rec.content;
	const content = typeof raw === "string" ? [{ type: "text", text: raw }] : Array.isArray(raw) ? raw : [];
	return { ...message, content: first ? [note, ...content] : [...content, note] } as AgentMessage;
}

export function withSearchRecords(messages: AgentMessage[]): AgentMessage[] | undefined {
	if (
		!Array.isArray(messages) ||
		!messages.some(
			(message) =>
				message?.role === "assistant" &&
				Boolean((message as unknown as Record<string, unknown>)[SEARCH_RECORD_FIELD]),
		)
	) {
		return undefined;
	}
	const out: AgentMessage[] = [];
	for (let i = 0; i < messages.length; i++) {
		const message = messages[i];
		out.push(message);
		if (message?.role !== "assistant") continue;
		const record = (message as unknown as Record<string, unknown>)[SEARCH_RECORD_FIELD] as
			| WebSearchRecord
			| undefined;
		if (!record) continue;
		const note = { type: "text" as const, text: searchRecordText(record) };
		let end = i + 1;
		while (messages[end]?.role === "toolResult") end++;
		if (end > i + 1) {
			out.push(...messages.slice(i + 1, end - 1), appendNoteToMessage(messages[end - 1], note, false));
			i = end - 1;
		} else if (messages[i + 1]?.role === "user") {
			out.push(appendNoteToMessage(messages[i + 1], note, true));
			i++;
		} else if (!Array.isArray(message.content) || !message.content.some((block) => block?.type === "toolCall")) {
			out.push({ role: "user", content: [note], timestamp: message.timestamp });
		}
	}
	return out;
}

function sanitizeIdentifier(value: unknown): string | undefined {
	if (typeof value !== "string" || value.length > 160) return undefined;
	if (!/^[a-zA-Z0-9_.:/-]+$/.test(value)) return undefined;
	if (/^(sk-|bearer|eyJ)/i.test(value)) return undefined;
	return value;
}

function sanitizeStatusCode(value: unknown): number | undefined {
	return typeof value === "number" && Number.isInteger(value) && value >= 100 && value <= 599 ? value : undefined;
}

function readHeaderValue(headers: unknown, key: string): string | undefined {
	if (!headers || typeof headers !== "object") return undefined;
	if ("get" in headers && typeof (headers as { get?: unknown }).get === "function") {
		const val = (headers as { get: (k: string) => string | null }).get(key);
		return typeof val === "string" ? val : undefined;
	}
	for (const [name, value] of Object.entries(headers as Record<string, unknown>)) {
		if (name.toLowerCase() === key && typeof value === "string") return value;
	}
	return undefined;
}

export interface ProviderProtocolDeps {
	isOAuth(provider: string): boolean;
	appendDiagnosticEntry?: (detail: Record<string, unknown>) => void;
	logDiagnostic?: (line: string) => void;
}

export class ProviderProtocolController {
	private config: ProviderProtocolConfig;
	private readonly deps: ProviderProtocolDeps;
	private readonly explicitCacheRetentionEnv: boolean;

	// Diagnostics state
	private diagResponse: Record<string, unknown> = {};
	private diagLast = "";

	// Anthropic thinking display fallback state
	private readonly displayRejections = new Map<string, number>();
	private readonly displayDisabled = new Set<string>();
	private readonly displaySummarizeNext = new Set<string>();
	private pendingDisplayKey: string | null = null;

	// Parallel tool calls fallback state
	private readonly parallelDisabled = new Set<string>();
	private pendingParallelKey: string | null = null;

	// Native web search per-turn collector state
	private anthropicSearchActive = false;
	private searchCollector: SearchCollector | null = null;

	constructor(
		initialConfig: ProviderProtocolConfig,
		deps: ProviderProtocolDeps,
		explicitCacheRetentionEnv = Boolean(process.env.PI_CACHE_RETENTION),
	) {
		this.config = { ...initialConfig };
		this.deps = deps;
		this.explicitCacheRetentionEnv = explicitCacheRetentionEnv;
	}

	getConfig(): ProviderProtocolConfig {
		return { ...this.config };
	}

	setConfig(patch: Partial<ProviderProtocolConfig> | null): ProviderProtocolConfig {
		if (patch === null) {
			this.config = {};
			return this.getConfig();
		}
		if (patch.diagnostics !== undefined) this.config.diagnostics = patch.diagnostics;
		if (patch.parallelToolCalls !== undefined) this.config.parallelToolCalls = patch.parallelToolCalls;
		if (patch.fastMode !== undefined) this.config.fastMode = patch.fastMode;
		if (patch.thinkingDisplay !== undefined) this.config.thinkingDisplay = patch.thinkingDisplay;
		if (patch.nativeWebSearch !== undefined) this.config.nativeWebSearch = patch.nativeWebSearch;
		if (patch.cacheRetentionPolicy !== undefined) this.config.cacheRetentionPolicy = patch.cacheRetentionPolicy;
		return this.getConfig();
	}

	resolveCacheRetention(
		model: Model<any> | undefined,
		explicitCacheRetention?: CacheRetention,
	): CacheRetention | undefined {
		if (explicitCacheRetention || this.explicitCacheRetentionEnv) return undefined;
		if (this.config.cacheRetentionPolicy !== "auto") return undefined;
		if (wantsAutoLongCache(model, this.deps.isOAuth("anthropic"))) {
			return "long";
		}
		return undefined;
	}

	private endpointKey(model: Model<any>): string {
		return `${model.provider ?? ""}|${model.baseUrl ?? ""}|${model.id}`;
	}

	private recordDiagnostic(
		model: { provider?: unknown; api?: unknown; id?: unknown } | undefined,
		fields: Record<string, unknown>,
	): void {
		const detail: Record<string, unknown> = {
			provider: sanitizeIdentifier(model?.provider),
			api: sanitizeIdentifier(model?.api),
			model: sanitizeIdentifier(model?.id),
			...fields,
		};
		const json = JSON.stringify(detail);
		if (json === this.diagLast) return;
		this.diagLast = json;
		try {
			this.deps.appendDiagnosticEntry?.(JSON.parse(json) as Record<string, unknown>);
		} catch {
			// Best effort
		}
		const line = `[Inkstone/provider-error] ${json}`;
		try {
			if (this.deps.logDiagnostic) {
				this.deps.logDiagnostic(line);
			} else {
				console.error(line);
			}
		} catch {
			// Best effort
		}
	}

	transformPayload(payload: unknown, model: Model<any> | undefined, ultrafastSupported = false): unknown {
		let current = payload;

		// 1. provider-diagnostics reset
		if (this.config.diagnostics) {
			this.diagResponse = {};
			this.diagLast = "";
		}

		// 2. anthropic-progress-updates
		this.pendingDisplayKey = null;
		if (
			this.config.thinkingDisplay === "updates" &&
			model &&
			isProgressUpdateModel(model) &&
			current &&
			typeof current === "object" &&
			!Array.isArray(current)
		) {
			const record = current as Record<string, unknown>;
			const thinking = record.thinking;
			if (thinking && typeof thinking === "object" && !Array.isArray(thinking) && "display" in thinking) {
				const key = this.endpointKey(model);
				if (!this.displayDisabled.has(key) && !this.displaySummarizeNext.delete(key)) {
					this.pendingDisplayKey = key;
					current = withProgressUpdates(record);
				}
			}
		}

		// 3. parallel-tool-calls
		this.pendingParallelKey = null;
		if (this.config.parallelToolCalls && model) {
			const next = withParallelToolCalls(current, model);
			if (next) {
				const key = this.endpointKey(model);
				if (!this.parallelDisabled.has(key)) {
					this.pendingParallelKey = key;
					current = next;
				}
			}
		}

		// 4. native-web-search
		this.anthropicSearchActive = false;
		this.searchCollector = null;
		if (this.config.nativeWebSearch && model) {
			const kind = nativeSearchKind(model, this.deps.isOAuth("anthropic"));
			const next = withNativeSearch(current, kind);
			const currentTools =
				current && typeof current === "object" && Array.isArray((current as { tools?: unknown }).tools)
					? (current as { tools: unknown[] }).tools
					: [];
			const active =
				Boolean(next) ||
				(kind === "anthropic" &&
					currentTools.some(
						(tool) =>
							tool &&
							typeof tool === "object" &&
							(tool as { type?: unknown }).type === ANTHROPIC_SEARCH_TOOL.type,
					));
			this.anthropicSearchActive = kind === "anthropic" && active;
			if (active) {
				this.searchCollector = createSearchCollector();
			}
			if (next) {
				current = next;
			}
		}

		// 5. fast-mode
		if (
			this.config.fastMode === "ultrafast" &&
			ultrafastSupported &&
			model &&
			fastModeSupported(model) &&
			this.deps.isOAuth(model.provider) &&
			(current as { model?: unknown } | null)?.model === model.id
		) {
			const next = withFastServiceTier(current, "ultrafast");
			if (next) current = next;
		} else if (this.config.fastMode === true && model && fastModeSupported(model)) {
			const next = withFastServiceTier(current);
			if (next) current = next;
		}

		return current;
	}

	onResponse(response: { status: number; headers?: unknown }, model?: Model<any>): void {
		if (!this.config.diagnostics) return;
		try {
			const status = sanitizeStatusCode(response.status);
			const requestId = sanitizeIdentifier(
				readHeaderValue(response.headers, "x-request-id") ??
					readHeaderValue(response.headers, "request-id") ??
					readHeaderValue(response.headers, "openai-request-id"),
			);
			const traceId = sanitizeIdentifier(readHeaderValue(response.headers, "cf-ray"));
			this.diagResponse = {
				...(status !== undefined ? { status } : {}),
				...(requestId !== undefined ? { requestId } : {}),
				...(traceId !== undefined ? { traceId } : {}),
			};
			this.diagLast = "";
			if (status !== undefined && status >= 400) {
				this.recordDiagnostic(model, { event: "http_error", ...this.diagResponse });
			}
		} catch {
			// Best effort
		}
	}

	onProviderStreamEvent(data: unknown, model?: Model<any>): void {
		if (this.config.diagnostics && data && typeof data === "object") {
			try {
				const rec = data as Record<string, unknown>;
				const resp = rec.response as { id?: unknown; error?: Record<string, unknown> } | undefined;
				const responseId = sanitizeIdentifier(resp?.id ?? rec.response_id);
				if (rec.type === "response.created") {
					this.diagResponse = { ...this.diagResponse, ...(responseId ? { responseId } : {}) };
				} else if (rec.type === "error" || rec.type === "response.failed") {
					const errObj = (resp?.error ?? rec.error) as Record<string, unknown> | undefined;
					const status = sanitizeStatusCode(rec.status ?? errObj?.status);
					this.recordDiagnostic(model, {
						...this.diagResponse,
						event: rec.type,
						...(sanitizeIdentifier(rec.code ?? errObj?.code)
							? { code: sanitizeIdentifier(rec.code ?? errObj?.code) }
							: {}),
						...(sanitizeIdentifier(errObj?.type) ? { errorType: sanitizeIdentifier(errObj?.type) } : {}),
						...(status !== undefined ? { status } : {}),
						...(responseId ? { responseId } : {}),
					});
				}
			} catch {
				// Best effort
			}
		}
		this.searchCollector?.observe(data);
	}

	onMessageEnd(message: AgentMessage): AgentMessage | undefined {
		if (message.role !== "assistant") return undefined;
		let current: AssistantMessage = message;
		let changed = false;

		if (this.pendingDisplayKey) {
			const key = this.pendingDisplayKey;
			this.pendingDisplayKey = null;
			if (current.stopReason !== "error") {
				if (current.stopReason !== "aborted") {
					this.displayRejections.delete(key);
				}
			} else if (isDisplayRejection(current)) {
				const count = (this.displayRejections.get(key) ?? 0) + 1;
				this.displayRejections.set(key, count);
				if (count >= 2) this.displayDisabled.add(key);
				this.displaySummarizeNext.add(key);
				current = { ...current, errorMessage: `${current.errorMessage}\n${DISPLAY_REJECTED_RETRY_HINT}` };
				changed = true;
			}
		}

		if (this.pendingParallelKey) {
			const key = this.pendingParallelKey;
			this.pendingParallelKey = null;
			if (isParallelRejection(current)) {
				this.parallelDisabled.add(key);
				current = { ...current, errorMessage: `${current.errorMessage}\n${PARALLEL_REJECTED_RETRY_HINT}` };
				changed = true;
			}
		}

		if (this.searchCollector || this.anthropicSearchActive) {
			const collector = this.searchCollector;
			const anthropicSearch = this.anthropicSearchActive;
			this.searchCollector = null;
			this.anthropicSearchActive = false;

			const record = collector?.record() ?? null;
			const first = anthropicSearch ? (collector?.firstUsage() ?? null) : null;
			const linked = anthropicSearch ? withCitationLinks(current, collector?.textCitations()) : undefined;
			const joined = anthropicSearch ? joinCitedText(linked ?? current) : undefined;
			if (record || joined || linked) {
				const base = joined ?? linked ?? current;
				const calibrated = withContextUsage(base, first, Boolean(record));
				current = record ? ({ ...calibrated, [SEARCH_RECORD_FIELD]: record } as AssistantMessage) : calibrated;
				changed = true;
			}
		}

		return changed ? current : undefined;
	}

	transformContext(messages: AgentMessage[]): AgentMessage[] {
		return withSearchRecords(messages) ?? messages;
	}
}
