/**
 * What the system part of a request is made of: estimated tokens per system prompt section, context file,
 * skill, MCP server listing and tool declaration. Hosts show it as a breakdown of the context besides messages.
 */

import type { Tool } from "@earendil-works/pi-ai";
import type { ToolInfo } from "./extensions/types.ts";
import { isMcpToolName } from "./mcp-servers.ts";
import { formatSkillEntry, type Skill } from "./skills.ts";
import { renderContextFile } from "./system-prompt.ts";

export interface ContextSourceEntry {
	name: string;
	tokens: number;
}

export interface ContextSourceServer extends ContextSourceEntry {
	/** The section that lists the server: `mcp_servers` before it connects, `codemode` after. */
	section: string;
}

export interface ContextSourceTool extends ContextSourceEntry {
	/** An MCP tool (`mcp__<server>__<tool>`, or a tool in an `mcp__` namespace). */
	mcp: boolean;
	/** Declared to the model; otherwise reachable through codemode or `tool_search` without a declaration. */
	declared: boolean;
}

export interface ContextSources {
	/** System prompt sections in prompt order; `preamble` is the untagged head, or the whole forced prompt. */
	sections: ContextSourceEntry[];
	/** Entries of the `project_context` section, named by path. */
	contextFiles: ContextSourceEntry[];
	/** Entries of the `skills` section. */
	skills: ContextSourceEntry[];
	mcpServers: ContextSourceServer[];
	tools: ContextSourceTool[];
}

export interface ContextSourcesInput {
	/** The sections the model has, keyed by name in prompt order; `preamble` is untagged. A null section is removed. */
	sections: Record<string, string | null>;
	/** A forced prompt replaces the sections on the request. */
	forcedPrompt?: string;
	contextFiles: ReadonlyArray<{ path: string; content: string }>;
	skills: readonly Skill[];
	/** The tool declarations requests carry. */
	declaredTools: readonly Tool[];
	/** Every registered tool. */
	tools: readonly ToolInfo[];
	/** Tools that requests leave undeclared although they are selected (`prepareLoadout` hidden declarations). */
	hiddenTools: ReadonlySet<string>;
}

// The sections that list MCP servers: `mcp_servers` (extensions/mcp) and `codemode` (extensions/codemode).
const SERVER_LISTING_SECTIONS = new Set(["mcp_servers", "codemode"]);
// A server's line (`- mcp__docs (codemode): ...` or `- mcp__docs: ...`) and the lines under it, such as the
// declarations of its tools, up to the next list item or the closing tag.
const SERVER_LINE = /^- (mcp__[^\s(:]+)[^\n]*(?:\n(?!- |<\/)[^\n]*)*/gm;

/** A rough token count: four ASCII characters or one other character per token, which suits CJK text. */
export function estimateTextTokens(text: string): number {
	let ascii = 0;
	for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) < 128) ascii++;
	return Math.ceil(ascii / 4 + (text.length - ascii));
}

function declarationTokens(tool: Pick<Tool, "name" | "description" | "parameters">): number {
	return estimateTextTokens(
		JSON.stringify({ name: tool.name, description: tool.description, parameters: tool.parameters }),
	);
}

function isMcpTool(tool: { name: string; namespace?: { name: string } }): boolean {
	return isMcpToolName(tool.name) || (tool.namespace?.name.startsWith("mcp__") ?? false);
}

export function buildContextSources(input: ContextSourcesInput): ContextSources {
	const sectionTexts: Array<[string, string]> =
		input.forcedPrompt === undefined
			? Object.entries(input.sections).filter((entry): entry is [string, string] => entry[1] !== null)
			: [["preamble", input.forcedPrompt]];
	const sections = sectionTexts.map(([name, text]) => ({ name, tokens: estimateTextTokens(text) }));
	const has = (name: string) => sectionTexts.some(([section]) => section === name);

	const contextFiles = has("project_context")
		? input.contextFiles.map((file) => ({ name: file.path, tokens: estimateTextTokens(renderContextFile(file)) }))
		: [];
	const skills = has("skills")
		? input.skills
				.filter((skill) => !skill.disableModelInvocation)
				.map((skill) => ({ name: skill.name, tokens: estimateTextTokens(formatSkillEntry(skill)) }))
		: [];

	const mcpServers: ContextSourceServer[] = [];
	for (const [section, text] of sectionTexts) {
		if (!SERVER_LISTING_SECTIONS.has(section)) continue;
		for (const match of text.matchAll(SERVER_LINE)) {
			mcpServers.push({ name: match[1], tokens: estimateTextTokens(match[0]), section });
		}
	}

	const registered = new Map(input.tools.map((tool) => [tool.name, tool]));
	const declared = new Set<string>();
	const tools: ContextSourceTool[] = [];
	for (const tool of input.declaredTools) {
		if (input.hiddenTools.has(tool.name) || declared.has(tool.name)) continue;
		declared.add(tool.name);
		const info = registered.get(tool.name);
		tools.push({ name: tool.name, tokens: declarationTokens(tool), mcp: isMcpTool(info ?? tool), declared: true });
	}
	for (const tool of input.tools) {
		if (declared.has(tool.name)) continue;
		const reachable =
			tool.exposure === "codemode" || tool.exposure === "deferred" || input.hiddenTools.has(tool.name);
		if (!reachable) continue;
		tools.push({ name: tool.name, tokens: declarationTokens(tool), mcp: isMcpTool(tool), declared: false });
	}

	return { sections, contextFiles, skills, mcpServers, tools };
}
