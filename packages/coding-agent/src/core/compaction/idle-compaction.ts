/**
 * Idle compaction: summarize a long conversation while the provider still has it cached, and put the summary in place
 * only when the next prompt arrives after that cache is gone. A prompt that arrives earlier keeps the full context.
 */

import { type CacheRetention, getPromptCacheTtlMs, type Model, type Usage } from "@earendil-works/pi-ai";
import type { SessionEntry, SessionProjection } from "../session-manager.ts";
import { calculateContextTokens, estimateTokens } from "./compaction.ts";
import {
	type CapturedProviderRequest,
	collectHistoryUpToAnchor,
	DEFAULT_PROMPT_FIXED_TOKENS,
	estimateFixedPayloadTokens,
	type SpeculativeCompactionArtifact,
} from "./fast-compaction.ts";

/** Session entry that keeps a prepared summary, so it outlives the process that prepared it. */
export const IDLE_SUMMARY_ENTRY_TYPE = "yan-idle-summary";
export const IDLE_SUMMARY_USAGE_KIND = "idle_compaction";

/**
 * Smaller conversations are left alone. What stays after a compaction (prompt, summary, recent messages, files) is
 * about 55k tokens, so below this size the summary costs too much of what a rebuilt cache would.
 */
export const IDLE_COMPACTION_MIN_TOKENS = 150_000;

/**
 * A large system prompt, many tools, or long instruction files stay in full, so a big context alone does not mean that
 * a summary frees much. On the model where preparing one costs the most compared with writing the cache again (Codex),
 * freeing this much pays off when about every second summary gets used; Claude needs one in four.
 */
export const IDLE_COMPACTION_MIN_FREED_TOKENS = 60_000;

/** What a compaction usually puts in place of the messages it removes: summary, user messages, and current files. */
const REPLACEMENT_TOKENS = 23_000;

/** A prepared summary keeps everything after it verbatim. Once that much has been added, a new one pays for itself. */
export const IDLE_SUMMARY_MAX_GROWTH_TOKENS = 30_000;

/** Below this share of cached input the summary request paid full price: preparing again would waste more. */
const MIN_CACHED_SHARE = 0.5;

const MINUTE_MS = 60_000;

export interface PromptCacheLifetime {
	/** The conversation is still cached this long after its last request. */
	hotMs: number;
	/** The cache is taken as gone this long after the last request. Between the two nobody promises either. */
	coldMs: number;
}

/**
 * How long a conversation stays cached after its last request; undefined when the provider does not say, because a
 * summary prepared from a cold cache costs more than it can save.
 *
 * - Models with `promptCache` (Anthropic, Copilot's Claude models): the lifetime is exact.
 * - OpenAI API from GPT-5.6 on: at least 30 minutes, possibly longer.
 *   https://developers.openai.com/api/docs/guides/prompt-caching (read 2026-12-31)
 * - Codex with a ChatGPT login: undocumented. Users measured in openai/codex#68640 (read 2026-12-31) that requests
 *   missed the cache after gaps under 1 h in 3.5% of cases (15 of 433), 1 to 2 h in 37%, 2 to 6 h in 61%, more in 96%.
 *
 * Both OpenAI services bill cache writes from GPT-5.6 on, which is how the catalog tells those models apart.
 */
export function getPromptCacheLifetime(
	model: Model<any>,
	retention: CacheRetention | undefined,
): PromptCacheLifetime | undefined {
	const ttlMs = getPromptCacheTtlMs(model, retention ? { cacheRetention: retention } : undefined);
	if (ttlMs !== undefined) return { hotMs: ttlMs, coldMs: ttlMs };
	if (retention === "none" || !(model.cost.cacheWrite > 0)) return undefined;
	if (model.provider === "openai-codex") return { hotMs: 60 * MINUTE_MS, coldMs: 120 * MINUTE_MS };
	if (model.provider === "openai") return { hotMs: 30 * MINUTE_MS, coldMs: 60 * MINUTE_MS };
	return undefined;
}

/**
 * When to prepare, counted from the last request: late enough that most returning users never cost a summary, early
 * enough that the request still starts on a warm cache. Cache warming refreshes a five-minute cache at 270 s, so the
 * check comes just after it and sees whether that happened.
 */
export function getIdleSummaryDelayMs(lifetime: PromptCacheLifetime): number {
	const margin = lifetime.hotMs <= 10 * MINUTE_MS ? Math.min(20_000, lifetime.hotMs * 0.2) : lifetime.hotMs * 0.1;
	return lifetime.hotMs - margin;
}

/** About how much smaller the context gets when everything before `firstKeptEntryId` is replaced by a summary. */
export function estimateIdleCompactionFreedTokens(
	branch: SessionEntry[],
	projection: SessionProjection,
	firstKeptEntryId: string,
	contextTokens: number,
	lastRequest: CapturedProviderRequest,
): number {
	// Another compaction ends up about where the last one did, and the first answer after that one measured it.
	const lastCompactionIdx = branch.findLastIndex((entry) => entry.type === "compaction");
	if (lastCompactionIdx >= 0) {
		for (const entry of branch.slice(lastCompactionIdx + 1)) {
			if (entry.type !== "message" || entry.message.role !== "assistant") continue;
			const sizeAfterCompaction = calculateContextTokens(entry.message.usage);
			if (sizeAfterCompaction > 0) return contextTokens - sizeAfterCompaction;
		}
	}

	let removed = 0;
	let kept = 0;
	let reachedKept = false;
	for (const { sourceEntry, messages } of projection.entries) {
		reachedKept ||= sourceEntry.id === firstKeptEntryId;
		for (const message of messages) {
			if (message.role === "system") continue;
			if (reachedKept) kept += estimateTokens(message);
			else removed += estimateTokens(message);
		}
	}
	if (removed === 0) return 0;
	const fixedTokens =
		lastRequest.fixedTokens ?? estimateFixedPayloadTokens(lastRequest.payload) ?? DEFAULT_PROMPT_FIXED_TOKENS;
	const conversationTokens = Math.max(0, contextTokens - fixedTokens);
	return Math.round((conversationTokens * removed) / (removed + kept)) - REPLACEMENT_TOKENS;
}

/** The persisted part of a prepared summary; the summarized messages are read back from the session. */
interface IdleSummaryData {
	version: 1;
	anchorEntryId: string;
	provider: string;
	modelId: string;
	summary: string;
	usage?: Usage;
	fastMs: number;
	calls: number;
	lengthRetries: number;
	tokensAtAnchor: number;
	fixedTokens?: number;
	/** Context size when the summary was prepared. */
	contextTokens: number;
	/** Start of the summary request, which read and so renewed the conversation's cache. */
	requestedAt: number;
	/** False when the provider had no cache for the request. */
	cached: boolean;
}

export interface SavedIdleSummary {
	artifact: SpeculativeCompactionArtifact;
	contextTokens: number;
}

export function createIdleSummaryData(
	artifact: SpeculativeCompactionArtifact,
	contextTokens: number,
	requestedAt: number,
): IdleSummaryData {
	const usage = artifact.usage;
	const prompt = usage ? usage.input + usage.cacheRead + usage.cacheWrite : 0;
	return {
		version: 1,
		anchorEntryId: artifact.anchorEntryId,
		provider: artifact.provider,
		modelId: artifact.modelId,
		summary: artifact.summary,
		...(usage ? { usage } : {}),
		fastMs: artifact.fastMs,
		calls: artifact.calls,
		lengthRetries: artifact.lengthRetries,
		tokensAtAnchor: artifact.tokensAtAnchor,
		...(artifact.fixedTokens !== undefined ? { fixedTokens: artifact.fixedTokens } : {}),
		contextTokens,
		requestedAt,
		cached: usage !== undefined && prompt > 0 && usage.cacheRead / prompt >= MIN_CACHED_SHARE,
	};
}

/** Reads entry data written by `createIdleSummaryData`; session files can be edited or come from another version. */
function parseIdleSummaryData(entry: SessionEntry): IdleSummaryData | undefined {
	if (entry.type !== "custom" || entry.customType !== IDLE_SUMMARY_ENTRY_TYPE) return undefined;
	const data = entry.data as Partial<IdleSummaryData> | undefined;
	if (
		data?.version !== 1 ||
		typeof data.anchorEntryId !== "string" ||
		typeof data.provider !== "string" ||
		typeof data.modelId !== "string" ||
		typeof data.summary !== "string" ||
		!data.summary ||
		typeof data.tokensAtAnchor !== "number" ||
		typeof data.contextTokens !== "number" ||
		typeof data.requestedAt !== "number"
	) {
		return undefined;
	}
	return data as IdleSummaryData;
}

/** The newest prepared summary since the last compaction, or undefined when none is there or it no longer applies. */
export function findSavedIdleSummary(branch: SessionEntry[], model: Model<any>): SavedIdleSummary | undefined {
	for (let i = branch.length - 1; i >= 0; i--) {
		if (branch[i].type === "compaction") return undefined;
		const data = parseIdleSummaryData(branch[i]);
		if (!data) continue;
		if (data.provider !== model.provider || data.modelId !== model.id) return undefined;
		const anchorIdx = branch.findIndex((entry) => entry.id === data.anchorEntryId);
		if (anchorIdx < 0 || branch.slice(anchorIdx + 1).some((entry) => entry.type === "context_edit")) return undefined;
		const history = collectHistoryUpToAnchor(branch.slice(0, anchorIdx + 1));
		if (!history) return undefined;
		return {
			contextTokens: data.contextTokens,
			artifact: {
				anchorEntryId: data.anchorEntryId,
				provider: data.provider,
				modelId: data.modelId,
				summary: data.summary,
				usage: data.usage,
				fastMs: data.fastMs,
				calls: data.calls,
				lengthRetries: data.lengthRetries,
				tokensAtAnchor: data.tokensAtAnchor,
				summarizedMessages: history.messages,
				previousSummary: history.previousSummary,
				fileOps: history.fileOps,
				fixedTokens: data.fixedTokens,
				createdAt: data.requestedAt,
			},
		};
	}
	return undefined;
}

/** True when the last summary prepared for this model found no cache to read. */
export function idleSummaryMissedCache(branch: SessionEntry[], model: Model<any>): boolean {
	for (let i = branch.length - 1; i >= 0; i--) {
		const data = parseIdleSummaryData(branch[i]);
		if (data) return !data.cached && data.provider === model.provider && data.modelId === model.id;
	}
	return false;
}

/**
 * Start of the last request that wrote or read the conversation's cache for `model`: an answer, a cache warming, or a
 * prepared summary. Undefined after a compaction (nothing of the new context is cached yet) and for another model.
 */
export function getLastCacheUseAt(branch: SessionEntry[], model: Model<any>): number | undefined {
	for (let i = branch.length - 1; i >= 0; i--) {
		const entry = branch[i];
		if (entry.type === "compaction") return undefined;
		if (entry.type === "message" && entry.message.role === "assistant") {
			const { usage, provider, model: modelId, timestamp } = entry.message;
			if (usage.input + usage.cacheRead + usage.cacheWrite === 0) continue;
			return provider === model.provider && modelId === model.id ? timestamp : undefined;
		}
		if (entry.type === "usage" && entry.kind === "cache_warm") return Date.parse(entry.timestamp);
		const data = parseIdleSummaryData(entry);
		if (data?.cached && data.provider === model.provider && data.modelId === model.id) return data.requestedAt;
	}
	return undefined;
}
