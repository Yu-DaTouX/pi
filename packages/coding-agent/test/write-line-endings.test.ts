import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { createWriteTool, withExistingLineEnding } from "../src/core/tools/write.ts";

const dirs: string[] = [];
afterEach(() => {
	for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function dir(): string {
	const path = mkdtempSync(join(tmpdir(), "pi-write-eol-"));
	dirs.push(path);
	return path;
}

describe("withExistingLineEnding", () => {
	it("uses the line ending of the first line break of the existing file", () => {
		expect(withExistingLineEnding("a\nb\r\nc", "x\r\ny\n")).toBe("a\r\nb\r\nc");
		expect(withExistingLineEnding("a\r\nb\nc", "x\ny\r\n")).toBe("a\nb\nc");
	});

	it("leaves content alone without an existing file, a line break in it, or one in the file", () => {
		expect(withExistingLineEnding("a\nb", undefined)).toBe("a\nb");
		expect(withExistingLineEnding("single line", "x\r\n")).toBe("single line");
		expect(withExistingLineEnding("a\nb", "no breaks")).toBe("a\nb");
	});
});

describe("write tool line endings", () => {
	it("keeps CRLF when overwriting a CRLF file and writes new files as given", async () => {
		const root = dir();
		const crlf = join(root, "crlf.txt");
		writeFileSync(crlf, "old\r\nlines\r\n");
		const tool = createWriteTool(root);
		await tool.execute("call", { path: crlf, content: "new\nlines\n" });
		expect(readFileSync(crlf, "utf-8")).toBe("new\r\nlines\r\n");

		const fresh = join(root, "fresh.txt");
		await tool.execute("call", { path: fresh, content: "a\nb\n" });
		expect(readFileSync(fresh, "utf-8")).toBe("a\nb\n");
	});

	it("does not take line endings from a binary file", async () => {
		const root = dir();
		const binary = join(root, "data.bin");
		writeFileSync(binary, Buffer.from([0x00, 0x0d, 0x0a, 0x01]));
		await createWriteTool(root).execute("call", { path: binary, content: "a\nb" });
		expect(readFileSync(binary, "utf-8")).toBe("a\nb");
	});

	it("writes content as given with operations that cannot read the file", async () => {
		const written: string[] = [];
		const tool = createWriteTool(dir(), {
			operations: { writeFile: async (_path, content) => void written.push(content), mkdir: async () => {} },
		});
		await tool.execute("call", { path: "x.txt", content: "a\nb" });
		expect(written).toEqual(["a\nb"]);
	});
});
