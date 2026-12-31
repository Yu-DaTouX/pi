/**
 * RPC protocol types for headless operation.
 *
 * Commands are sent as JSON lines on stdin.
 * Responses and events are emitted as JSON lines on stdout.
 */

import type { AgentMessage, ThinkingLevel } from "@earendil-works/pi-agent-core";
import type { ImageContent, Model, Usage } from "@earendil-works/pi-ai";
import type {
	IdleCompactionStatus,
	PromptDisposition,
	QueuedInputDisposition,
	SessionStats,
	TurnModelOverride,
} from "../../core/agent-session.ts";
import type { BashResult } from "../../core/bash-executor.ts";
import type { CompactionResult } from "../../core/compaction/index.ts";
import type { ContextSources } from "../../core/context-sources.ts";
import type { ProviderProtocolConfig } from "../../core/provider-protocol.ts";
import type { SessionEntry, SessionTreeNode } from "../../core/session-manager.ts";
import type { RuntimeCompactionOverrides } from "../../core/settings-manager.ts";
import type { SourceInfo } from "../../core/source-info.ts";
import type { ProjectTrustDecision } from "../../core/trust-manager.ts";

export type RpcEntryView = "preview" | "compaction" | "leaf";
/** `get_session_stats` data: the session stats and what the system part of the next request is made of. */
export type RpcSessionStats = SessionStats & { contextSources: ContextSources };
export type RpcProjectedEntry = Pick<SessionEntry, "type" | "id" | "parentId" | "timestamp"> & Record<string, unknown>;
export type RpcFlatTreeNode = Pick<SessionTreeNode, "label" | "labelTimestamp"> & {
	entry: RpcProjectedEntry;
	parentId: string | null;
};

export interface RpcScopedModelEntry {
	provider: string;
	id: string;
	name: string;
	thinkingLevel?: ThinkingLevel;
}

export interface RpcExternalTurnStep {
	text: string;
	tools?: unknown[];
	thinking?: string;
	thinkingMs?: number;
	genTiming?: Record<string, unknown>;
	timestamp?: number;
}

export interface RpcAppendExternalTurnPayload {
	sessionId: string;
	continuation?: boolean;
	user?: string;
	userImages?: ImageContent[];
	assistant?: string;
	steps?: RpcExternalTurnStep[];
	model: string;
	provider?: string;
	api?: string;
	startedAt: number;
	endedAt: number;
	status?: string;
	error?: string;
	tools?: unknown[];
	thinking?: string;
	thinkingMs?: number;
	timing?: Record<string, unknown>;
	genTiming?: Record<string, unknown>;
	antigravity?: Record<string, unknown>;
}

export interface RpcAppendExternalCompactionPayload {
	sessionId: string;
	summary: string;
	firstKeptEntryId?: string;
	tokensBefore?: number;
	details?: unknown;
	usage?: Usage;
}

// ============================================================================
// RPC Commands (stdin)
// ============================================================================

export type RpcCommand =
	// Prompting
	| {
			id?: string;
			type: "prompt";
			message: string;
			images?: ImageContent[];
			streamingBehavior?: "steer" | "followUp";
			model?: { provider: string; modelId: string };
			thinkingLevel?: ThinkingLevel;
			automated?: boolean;
	  }
	| {
			id?: string;
			type: "steer";
			message: string;
			images?: ImageContent[];
			model?: { provider: string; modelId: string };
			thinkingLevel?: ThinkingLevel;
			automated?: boolean;
	  }
	| {
			id?: string;
			type: "follow_up";
			message: string;
			images?: ImageContent[];
			model?: { provider: string; modelId: string };
			thinkingLevel?: ThinkingLevel;
			automated?: boolean;
	  }
	| { id?: string; type: "abort" }
	| { id?: string; type: "clear_queue" }
	| { id?: string; type: "new_session"; parentSession?: string }

	// State
	| { id?: string; type: "get_codex_ultrafast" }
	| { id?: string; type: "get_state" }

	// Model
	| { id?: string; type: "set_model"; provider: string; modelId: string }
	| { id?: string; type: "cycle_model" }
	| { id?: string; type: "get_available_models" }

	// Thinking
	| { id?: string; type: "set_thinking_level"; level: ThinkingLevel }
	| { id?: string; type: "cycle_thinking_level" }
	| { id?: string; type: "get_available_thinking_levels" }

	// Queue modes
	| { id?: string; type: "set_steering_mode"; mode: "all" | "one-at-a-time" }
	| { id?: string; type: "set_follow_up_mode"; mode: "all" | "one-at-a-time" }

	// Compaction
	| { id?: string; type: "compact"; customInstructions?: string }
	| { id?: string; type: "set_auto_compaction"; enabled: boolean }
	| { id?: string; type: "prepare_idle_compaction" }
	| {
			id?: string;
			type: "set_runtime_config";
			compaction?: RuntimeCompactionOverrides | null;
			pendingModelSwitch?: TurnModelOverride | null;
			provider?: Partial<ProviderProtocolConfig> | null;
	  }
	| { id?: string; type: "get_runtime_config" }

	// Retry
	| { id?: string; type: "set_auto_retry"; enabled: boolean }
	| { id?: string; type: "abort_retry" }

	// Bash
	| { id?: string; type: "bash"; command: string; excludeFromContext?: boolean }
	| { id?: string; type: "abort_bash" }

	// Session
	| { id?: string; type: "get_session_stats" }
	| { id?: string; type: "export_html"; outputPath?: string }
	| { id?: string; type: "switch_session"; sessionPath: string }
	| { id?: string; type: "fork"; entryId: string }
	| { id?: string; type: "clone" }
	| { id?: string; type: "get_fork_messages" }
	| { id?: string; type: "get_entries"; since?: string; expectedSessionId?: string; view?: RpcEntryView }
	| {
			id?: string;
			type: "get_tree";
			expectedSessionId?: string;
			slim?: boolean;
			flat?: boolean;
			previewMaxChars?: number;
	  }
	| {
			id?: string;
			type: "navigate_tree";
			targetId: string;
			summarize?: boolean;
			customInstructions?: string;
			replaceInstructions?: boolean;
			label?: string;
	  }
	| { id?: string; type: "set_label"; targetId: string; label?: string | null }
	| { id?: string; type: "reload" }
	| { id?: string; type: "get_package_resources" }
	| { id?: string; type: "get_scoped_models" }
	| { id?: string; type: "set_scoped_models"; patterns?: string[] | null }
	| { id?: string; type: "get_project_trust"; cwd?: string }
	| { id?: string; type: "set_project_trust"; cwd?: string; decision: ProjectTrustDecision }
	| ({ id?: string; type: "append_external_turn" } & RpcAppendExternalTurnPayload)
	| ({ id?: string; type: "append_external_compaction" } & RpcAppendExternalCompactionPayload)
	| { id?: string; type: "get_last_assistant_text" }
	| { id?: string; type: "set_session_name"; name: string }

	// Messages
	| { id?: string; type: "get_messages" }

	// Commands (available for invocation via prompt)
	| { id?: string; type: "get_commands" };

// ============================================================================
// RPC Slash Command (for get_commands response)
// ============================================================================

/** A command available for invocation via prompt */
export interface RpcSlashCommand {
	/** Command name (without leading slash) */
	name: string;
	/** Human-readable description */
	description?: string;
	/** What kind of command this is */
	source: "extension" | "prompt" | "skill";
	/** Source metadata for the owning resource */
	sourceInfo: SourceInfo;
}

// ============================================================================
// RPC State
// ============================================================================

export interface RpcSessionState {
	model?: Model<any>;
	thinkingLevel: ThinkingLevel;
	isStreaming: boolean;
	isCompacting: boolean;
	steeringMode: "all" | "one-at-a-time";
	followUpMode: "all" | "one-at-a-time";
	sessionFile?: string;
	sessionId: string;
	sessionName?: string;
	autoCompactionEnabled: boolean;
	/** An idle summary could still be prepared from the provider's cache, or is being prepared. */
	idleCompactionPending: boolean;
	messageCount: number;
	pendingMessageCount: number;
}

// ============================================================================
// RPC Responses (stdout)
// ============================================================================

// Success responses with data
export type RpcResponse =
	// Prompting
	| { id?: string; type: "response"; command: "prompt"; success: true; data: { disposition: PromptDisposition } }
	| { id?: string; type: "response"; command: "steer"; success: true; data: { disposition: QueuedInputDisposition } }
	| {
			id?: string;
			type: "response";
			command: "follow_up";
			success: true;
			data: { disposition: QueuedInputDisposition };
	  }
	| { id?: string; type: "response"; command: "abort"; success: true }
	| {
			id?: string;
			type: "response";
			command: "clear_queue";
			success: true;
			data: { steering: string[]; followUp: string[] };
	  }
	| { id?: string; type: "response"; command: "new_session"; success: true; data: { cancelled: boolean } }

	// State
	| {
			id?: string;
			type: "response";
			command: "get_codex_ultrafast";
			success: true;
			data: { modelId?: string; supported: boolean };
	  }
	| { id?: string; type: "response"; command: "get_state"; success: true; data: RpcSessionState }

	// Model
	| {
			id?: string;
			type: "response";
			command: "set_model";
			success: true;
			data: Model<any>;
	  }
	| {
			id?: string;
			type: "response";
			command: "cycle_model";
			success: true;
			data: { model: Model<any>; thinkingLevel: ThinkingLevel; isScoped: boolean } | null;
	  }
	| {
			id?: string;
			type: "response";
			command: "get_available_models";
			success: true;
			data: { models: Model<any>[] };
	  }

	// Thinking
	| { id?: string; type: "response"; command: "set_thinking_level"; success: true }
	| {
			id?: string;
			type: "response";
			command: "cycle_thinking_level";
			success: true;
			data: { level: ThinkingLevel } | null;
	  }
	| {
			id?: string;
			type: "response";
			command: "get_available_thinking_levels";
			success: true;
			data: { levels: ThinkingLevel[] };
	  }

	// Queue modes
	| { id?: string; type: "response"; command: "set_steering_mode"; success: true }
	| { id?: string; type: "response"; command: "set_follow_up_mode"; success: true }

	// Compaction
	| { id?: string; type: "response"; command: "compact"; success: true; data: CompactionResult }
	| { id?: string; type: "response"; command: "set_auto_compaction"; success: true }
	| {
			id?: string;
			type: "response";
			command: "prepare_idle_compaction";
			success: true;
			data: { status: IdleCompactionStatus };
	  }
	| {
			id?: string;
			type: "response";
			command: "set_runtime_config";
			success: true;
			data: {
				compaction: {
					overrides: RuntimeCompactionOverrides;
					effective: {
						enabled: boolean;
						reserveTokens: number;
						keepRecentTokens: number;
						maxTokens?: number;
						windowRatio?: number;
						strategy?: "classic" | "fast";
						reinjectFiles?: boolean;
						historySnapshot?: boolean;
						idle?: boolean;
					};
				};
				pendingModelSwitch: TurnModelOverride | null;
				provider: ProviderProtocolConfig;
			};
	  }
	| {
			id?: string;
			type: "response";
			command: "get_runtime_config";
			success: true;
			data: {
				compaction: {
					overrides: RuntimeCompactionOverrides;
					effective: {
						enabled: boolean;
						reserveTokens: number;
						keepRecentTokens: number;
						maxTokens?: number;
						windowRatio?: number;
						strategy?: "classic" | "fast";
						reinjectFiles?: boolean;
						historySnapshot?: boolean;
						idle?: boolean;
					};
				};
				pendingModelSwitch: TurnModelOverride | null;
				provider: ProviderProtocolConfig;
			};
	  }

	// Retry
	| { id?: string; type: "response"; command: "set_auto_retry"; success: true }
	| { id?: string; type: "response"; command: "abort_retry"; success: true }

	// Bash
	| { id?: string; type: "response"; command: "bash"; success: true; data: BashResult }
	| { id?: string; type: "response"; command: "abort_bash"; success: true }

	// Session
	| { id?: string; type: "response"; command: "get_session_stats"; success: true; data: RpcSessionStats }
	| { id?: string; type: "response"; command: "export_html"; success: true; data: { path: string } }
	| { id?: string; type: "response"; command: "switch_session"; success: true; data: { cancelled: boolean } }
	| { id?: string; type: "response"; command: "fork"; success: true; data: { text: string; cancelled: boolean } }
	| { id?: string; type: "response"; command: "clone"; success: true; data: { cancelled: boolean } }
	| {
			id?: string;
			type: "response";
			command: "get_fork_messages";
			success: true;
			data: { messages: Array<{ entryId: string; text: string }> };
	  }
	| {
			id?: string;
			type: "response";
			command: "get_entries";
			success: true;
			data: { entries: SessionEntry[] | RpcProjectedEntry[]; leafId: string | null };
	  }
	| {
			id?: string;
			type: "response";
			command: "get_tree";
			success: true;
			data: { tree: SessionTreeNode[] | RpcFlatTreeNode[]; leafId: string | null };
	  }
	| {
			id?: string;
			type: "response";
			command: "navigate_tree";
			success: true;
			data: {
				cancelled: boolean;
				requestedTargetId: string;
				leafId: string | null;
				branchIds: string[];
				sessionFile: string | null;
			};
	  }
	| {
			id?: string;
			type: "response";
			command: "set_label";
			success: true;
			data: { targetId: string; label: string | null };
	  }
	| {
			id?: string;
			type: "response";
			command: "reload";
			success: true;
			data: { reloaded: true };
	  }
	| {
			id?: string;
			type: "response";
			command: "get_package_resources";
			success: true;
			data: { paths: string[] };
	  }
	| {
			id?: string;
			type: "response";
			command: "get_scoped_models";
			success: true;
			data: { scoped: RpcScopedModelEntry[]; enabledModels?: string[] };
	  }
	| {
			id?: string;
			type: "response";
			command: "set_scoped_models";
			success: true;
			data: { settingsFile: string; patterns: string[] | null; effective: "next-session" };
	  }
	| {
			id?: string;
			type: "response";
			command: "get_project_trust";
			success: true;
			data: { cwd: string; entry: string | null; decision: ProjectTrustDecision; effectiveTrusted: boolean };
	  }
	| {
			id?: string;
			type: "response";
			command: "set_project_trust";
			success: true;
			data: { cwd: string; entry: string; decision: ProjectTrustDecision };
	  }
	| {
			id?: string;
			type: "response";
			command: "append_external_turn";
			success: true;
			data: { userId?: string; assistantId: string; assistantIds: string[] };
	  }
	| {
			id?: string;
			type: "response";
			command: "append_external_compaction";
			success: true;
			data: { entryId: string };
	  }
	| {
			id?: string;
			type: "response";
			command: "get_last_assistant_text";
			success: true;
			data: { text: string | null };
	  }
	| { id?: string; type: "response"; command: "set_session_name"; success: true }

	// Messages
	| { id?: string; type: "response"; command: "get_messages"; success: true; data: { messages: AgentMessage[] } }

	// Commands
	| {
			id?: string;
			type: "response";
			command: "get_commands";
			success: true;
			data: { commands: RpcSlashCommand[] };
	  }

	// Error response (any command can fail)
	| { id?: string; type: "response"; command: string; success: false; error: string };

// ============================================================================
// Extension UI Events (stdout)
// ============================================================================

/** Emitted when an extension needs user input */
export type RpcExtensionUIRequest =
	| { type: "extension_ui_request"; id: string; method: "select"; title: string; options: string[]; timeout?: number }
	| { type: "extension_ui_request"; id: string; method: "confirm"; title: string; message: string; timeout?: number }
	| {
			type: "extension_ui_request";
			id: string;
			method: "input";
			title: string;
			placeholder?: string;
			timeout?: number;
	  }
	| { type: "extension_ui_request"; id: string; method: "editor"; title: string; prefill?: string }
	| {
			type: "extension_ui_request";
			id: string;
			method: "notify";
			message: string;
			notifyType?: "info" | "warning" | "error";
	  }
	| {
			type: "extension_ui_request";
			id: string;
			method: "setStatus";
			statusKey: string;
			statusText: string | undefined;
	  }
	| {
			type: "extension_ui_request";
			id: string;
			method: "setWidget";
			widgetKey: string;
			widgetLines: string[] | undefined;
			widgetPlacement?: "aboveEditor" | "belowEditor";
	  }
	| { type: "extension_ui_request"; id: string; method: "setTitle"; title: string }
	| { type: "extension_ui_request"; id: string; method: "set_editor_text"; text: string };

// ============================================================================
// Extension UI Commands (stdin)
// ============================================================================

/** Response to an extension UI request */
export type RpcExtensionUIResponse =
	| { type: "extension_ui_response"; id: string; value: string }
	| { type: "extension_ui_response"; id: string; confirmed: boolean }
	| { type: "extension_ui_response"; id: string; cancelled: true };

// ============================================================================
// Helper type for extracting command types
// ============================================================================

export type RpcCommandType = RpcCommand["type"];
