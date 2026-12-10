import { mkdir as fsMkdir, open as fsOpen, writeFile as fsWriteFile } from "fs/promises";
import { dirname } from "path";
import { type Static, Type } from "typebox";
import type { ExtensionContext, ToolDefinition } from "../extensions/types.ts";
import { withFileMutationQueue } from "./file-mutation-queue.ts";
import { resolveToCwd } from "./path-utils.ts";
import { writeRenderers } from "./renderers/write.ts";
import { type TypeBoxAgentTool, wrapToolDefinition } from "./tool-definition-wrapper.ts";

const writeSchema = Type.Object({
	path: Type.String({ description: "Path to the file to write (relative or absolute)" }),
	content: Type.String({ description: "Content to write to the file" }),
});

export const writeToolSystemPromptContribution = {
	snippet: "Create or overwrite files",
	guidelines: ["Use write only for new files or complete rewrites."],
} as const;

export type WriteToolInput = Static<typeof writeSchema>;

/**
 * Pluggable operations for the write tool.
 * Override these to delegate file writing to remote systems (for example SSH).
 */
export interface WriteOperations {
	/** Write content to a file */
	writeFile: (absolutePath: string, content: string) => Promise<void>;
	/** Create directory recursively */
	mkdir: (dir: string) => Promise<void>;
	/**
	 * Read the start of an existing text file, so an overwrite keeps its line endings. Resolves to undefined for a
	 * missing or binary file. Without it, content is written as given.
	 */
	readStart?: (absolutePath: string) => Promise<string | undefined>;
}

// Enough to find the first line break of any text file worth keeping the line endings of.
const START_BYTES = 64 * 1024;

async function readStart(path: string): Promise<string | undefined> {
	let file: Awaited<ReturnType<typeof fsOpen>> | undefined;
	try {
		file = await fsOpen(path, "r");
		if (!(await file.stat()).isFile()) return undefined;
		const buffer = Buffer.alloc(START_BYTES);
		const { bytesRead } = await file.read(buffer, 0, START_BYTES, 0);
		const start = buffer.subarray(0, bytesRead);
		return start.includes(0) ? undefined : start.toString("utf-8");
	} catch {
		return undefined;
	} finally {
		await file?.close();
	}
}

const defaultWriteOperations: WriteOperations = {
	writeFile: (path, content) => fsWriteFile(path, content, "utf-8"),
	mkdir: (dir) => fsMkdir(dir, { recursive: true }).then(() => {}),
	readStart,
};

/**
 * `content` with the line endings of the file it overwrites: models write LF, and turning a CRLF file into LF
 * rewrites every line in version control. Content without line breaks, or a file without one, is left as is.
 */
export function withExistingLineEnding(content: string, existingStart: string | undefined): string {
	if (existingStart === undefined || !content.includes("\n")) return content;
	const lf = existingStart.indexOf("\n");
	if (lf === -1) return content;
	const lfContent = content.replace(/\r\n/g, "\n");
	return lf > 0 && existingStart[lf - 1] === "\r" ? lfContent.replace(/\n/g, "\r\n") : lfContent;
}

export interface WriteToolOptions {
	/** Custom operations for file writing. Default: local filesystem */
	operations?: WriteOperations;
}

export function createWriteToolDefinition(
	cwd: string,
	options?: WriteToolOptions,
): ToolDefinition<typeof writeSchema, undefined> {
	const ops = options?.operations ?? defaultWriteOperations;
	return {
		name: "write",
		label: "write",
		description:
			"Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.",
		promptSnippet: writeToolSystemPromptContribution.snippet,
		promptGuidelines: [...writeToolSystemPromptContribution.guidelines],
		parameters: writeSchema,
		constrainedSampling: { type: "json_schema", strict: "prefer" },
		async execute(
			_toolCallId,
			{ path, content }: { path: string; content: string },
			signal?: AbortSignal,
			_onUpdate?,
			ctx?: ExtensionContext,
		) {
			const absolutePath = resolveToCwd(path, ctx?.cwd || cwd);
			const dir = dirname(absolutePath);
			return withFileMutationQueue(absolutePath, async () => {
				// Do not reject from an abort event listener here: that would release the
				// mutation queue while an in-flight filesystem operation may still finish.
				// Checking signal.aborted after each await observes the same aborts while
				// keeping the queue locked until the current operation has settled.
				const throwIfAborted = (): void => {
					if (signal?.aborted) throw new Error("Operation aborted");
				};

				throwIfAborted();
				// Create parent directories if needed.
				await ops.mkdir(dir);
				throwIfAborted();

				const existingStart = await ops.readStart?.(absolutePath);
				throwIfAborted();

				// Write the file contents.
				await ops.writeFile(absolutePath, withExistingLineEnding(content, existingStart));
				throwIfAborted();

				return {
					content: [{ type: "text", text: `Successfully wrote to ${path}` }],
					details: undefined,
				};
			});
		},
		...writeRenderers,
	};
}

export function createWriteTool(cwd: string, options?: WriteToolOptions): TypeBoxAgentTool<typeof writeSchema> {
	return wrapToolDefinition(createWriteToolDefinition(cwd, options));
}
