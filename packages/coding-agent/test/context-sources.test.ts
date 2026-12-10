import { describe, expect, it } from "vitest";
import { buildContextSources, type ContextSourcesInput, estimateTextTokens } from "../src/core/context-sources.ts";
import type { ToolInfo } from "../src/core/extensions/types.ts";
import type { Skill } from "../src/core/skills.ts";
import { createSyntheticSourceInfo } from "../src/core/source-info.ts";
import { buildSystemPromptSections } from "../src/core/system-prompt.ts";

const sourceInfo = createSyntheticSourceInfo("<test>", { source: "test" });

function tool(name: string, exposure: ToolInfo["exposure"], namespace?: string): ToolInfo {
	return {
		name,
		description: `${name} tool`,
		parameters: { type: "object", properties: {} },
		exposure,
		...(namespace ? { namespace: { name: namespace } } : {}),
		sourceInfo,
	};
}

function skill(name: string, disableModelInvocation = false): Skill {
	return {
		name,
		description: `${name} skill`,
		filePath: `/skills/${name}/SKILL.md`,
		baseDir: `/skills/${name}`,
		sourceInfo,
		disableModelInvocation,
	};
}

function input(overrides: Partial<ContextSourcesInput> = {}): ContextSourcesInput {
	return {
		sections: {},
		contextFiles: [],
		skills: [],
		declaredTools: [],
		tools: [],
		hiddenTools: new Set(),
		...overrides,
	};
}

describe("estimateTextTokens", () => {
	it("counts four ASCII characters or one other character per token", () => {
		expect(estimateTextTokens("")).toBe(0);
		expect(estimateTextTokens("abcd")).toBe(1);
		expect(estimateTextTokens("abcde")).toBe(2);
		expect(estimateTextTokens("中文")).toBe(2);
	});
});

describe("buildContextSources", () => {
	it("lists sections in prompt order and the entries of the context files and skills", () => {
		const contextFiles = [
			{ path: "/repo/AGENTS.md", content: "Use tabs." },
			{ path: "/repo/sub/AGENTS.md", content: "A much longer instruction file. ".repeat(20) },
		];
		const skills = [skill("office"), skill("internal", true)];
		const sections = buildSystemPromptSections({ cwd: "/repo", contextFiles, skills, selectedTools: ["read"] });
		const result = buildContextSources(input({ sections, contextFiles, skills }));

		expect(result.sections.map((section) => section.name)).toEqual(Object.keys(sections));
		expect(result.sections.find((section) => section.name === "project_context")?.tokens).toBe(
			estimateTextTokens(sections.project_context),
		);
		expect(result.contextFiles.map((file) => file.name)).toEqual(["/repo/AGENTS.md", "/repo/sub/AGENTS.md"]);
		expect(result.contextFiles[1].tokens).toBeGreaterThan(result.contextFiles[0].tokens);
		expect(result.skills.map((entry) => entry.name)).toEqual(["office"]);
	});

	it("leaves out context files and skills whose section the prompt does not have", () => {
		const result = buildContextSources(
			input({ sections: { preamble: "Hi" }, contextFiles: [{ path: "/a", content: "x" }], skills: [skill("s")] }),
		);
		expect(result.contextFiles).toEqual([]);
		expect(result.skills).toEqual([]);
	});

	it("counts a forced prompt as the preamble and drops removed sections", () => {
		expect(
			buildContextSources(input({ sections: { preamble: "a", cwd: "<cwd>\n/x\n</cwd>" }, forcedPrompt: "forced" }))
				.sections,
		).toEqual([{ name: "preamble", tokens: estimateTextTokens("forced") }]);
		expect(
			buildContextSources(input({ sections: { preamble: "a", gone: null } })).sections.map(
				(section) => section.name,
			),
		).toEqual(["preamble"]);
	});

	it("finds MCP servers in the mcp_servers and codemode sections with the lines under them", () => {
		const sections = {
			preamble: "Hi",
			rules: "<rules>\n- mcp__not_a_listing: a rule\n</rules>",
			mcp_servers:
				"<mcp_servers>\nMCP servers whose tools are not declared to you.\n- mcp__figma (codemode): design files\n</mcp_servers>",
			codemode: [
				"<codemode>",
				"Tools scripts can call: web_fetch",
				'Namespaces of tools scripts can call; a namespace is not a tool, api("<namespace>") shows its tools:',
				"- mcp__docs: library docs",
				"",
				"### `mcp__docs__search`",
				"declare function search(args: { query: string }): Promise<string>;",
				"- phone: phone tools",
				"</codemode>",
			].join("\n"),
		};
		const servers = buildContextSources(input({ sections })).mcpServers;
		expect(servers.map(({ name, section }) => [name, section])).toEqual([
			["mcp__figma", "mcp_servers"],
			["mcp__docs", "codemode"],
		]);
		expect(servers[1].tokens).toBeGreaterThan(estimateTextTokens("- mcp__docs: library docs"));
	});

	it("splits tools into declarations and tools reachable without one", () => {
		const tools = [
			tool("read", "direct"),
			tool("browser", "direct"),
			tool("mcp__docs__search", "codemode", "mcp__docs"),
			tool("lookup", "deferred", "mcp__wiki"),
			tool("note", "deferred"),
			tool("secret", "hidden"),
			tool("only_hidden", "direct"),
		];
		const declaredTools = [tool("read", "direct"), tool("only_hidden", "direct"), tool("read", "direct")];
		const result = buildContextSources(input({ tools, declaredTools, hiddenTools: new Set(["only_hidden"]) }));
		expect(result.tools.map(({ name, mcp, declared }) => [name, mcp, declared])).toEqual([
			["read", false, true],
			["mcp__docs__search", true, false],
			["lookup", true, false],
			["note", false, false],
			["only_hidden", false, false],
		]);
		expect(result.tools.every((entry) => entry.tokens > 0)).toBe(true);
	});
});
