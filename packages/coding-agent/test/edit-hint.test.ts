import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { createEditTool } from "../src/core/tools/edit.ts";
import { closestRegion, editNotFoundHint } from "../src/core/tools/edit-hint.ts";

const dirs: string[] = [];
afterEach(() => {
	for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function file(content: string): string {
	const dir = mkdtempSync(join(tmpdir(), "pi-edit-hint-"));
	dirs.push(dir);
	const path = join(dir, "file.ts");
	writeFileSync(path, content);
	return path;
}

const source = [
	"function a() {",
	"  return 1;",
	"}",
	"",
	"function greet(name: string) {",
	'    const text = "hello " + name;',
	"    console.log(text);",
	"    return text;",
	"}",
	"",
	"export default greet;",
].join("\n");

describe("closestRegion", () => {
	it("finds the region most oldText lines match ignoring indentation, with context lines", () => {
		const oldText =
			'function greet(name: string) {\n  const text = "hi " + name;\n  console.log(text);\n  return text;';
		const region = closestRegion(source, oldText);
		expect(region).toMatchObject({ from: 2, to: 10, matched: 3, total: 4 });
		expect(region?.lines[2]).toBe("function greet(name: string) {");
	});

	it("does not locate a region from short lines alone", () => {
		expect(closestRegion(source, "}\n\n}")).toBeUndefined();
		expect(closestRegion(source, "\n  \n")).toBeUndefined();
		expect(closestRegion(source, "nothing like this")).toBeUndefined();
	});
});

describe("editNotFoundHint", () => {
	it("says what is not the cause and flags literal escapes", () => {
		const hint = editNotFoundHint("x\ny", "\\u4e2d\\u6587", { bom: true, crlf: true });
		expect(hint).toContain("a UTF-8 BOM and CRLF line endings");
		expect(hint).toContain("literal \\uXXXX escape sequence");
		expect(editNotFoundHint("x\ny", "zzz", { bom: false, crlf: false })).toBe("");
	});

	it("fences the region with more backticks than it contains", () => {
		const hint = editNotFoundHint("intro\n```\ncode block\n```\noutro", "code block\nchanged", {
			bom: false,
			crlf: false,
		});
		expect(hint).toContain("````\nintro");
	});
});

describe("edit tool not-found errors", () => {
	it("append the closest current text to the failure", async () => {
		const path = file(source.replace(/\n/g, "\r\n"));
		const tool = createEditTool(process.cwd());
		const failure = tool.execute("call", {
			path,
			edits: [
				{ oldText: "function a() {", newText: "function a() {" },
				{ oldText: "    console.log(text);\n    return text + 1;", newText: "" },
			],
		});
		await expect(failure).rejects.toThrow(
			/Could not find edits\[1\][\s\S]*Closest current text in the file \(lines 5-10/,
		);
		await expect(failure).rejects.toThrow(/CRLF line endings/);
	});

	it("leave other failures as they are", async () => {
		const path = file("same\nsame\n");
		const tool = createEditTool(process.cwd());
		await expect(tool.execute("call", { path, edits: [{ oldText: "same", newText: "x" }] })).rejects.toThrow(
			/^Found 2 occurrences/,
		);
	});
});
