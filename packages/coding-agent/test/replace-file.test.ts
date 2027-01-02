import { execFileSync } from "node:child_process";
import {
	chmodSync,
	lstatSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	realpathSync,
	rmSync,
	statSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, test } from "vitest";
import { replaceFileSync } from "../src/utils/replace-file.ts";

describe("replaceFileSync", () => {
	let dir: string;
	let file: string;

	beforeEach(() => {
		dir = realpathSync(mkdtempSync(join(tmpdir(), "pi-replace-file-")));
		file = join(dir, "data.json");
		writeFileSync(file, "old content");
	});

	afterEach(() => {
		rmSync(dir, { recursive: true, force: true });
	});

	test("replaces the content and leaves no temporary file", () => {
		replaceFileSync(file, "new");

		expect(readFileSync(file, "utf8")).toBe("new");
		expect(readdirSync(dir)).toEqual(["data.json"]);
	});

	test.skipIf(process.platform === "win32")("keeps the mode and writes through a symlink", () => {
		chmodSync(file, 0o660);
		const alias = join(dir, "alias.json");
		symlinkSync(file, alias);

		replaceFileSync(alias, "new");

		expect(lstatSync(alias).isSymbolicLink()).toBe(true);
		expect(readFileSync(file, "utf8")).toBe("new");
		expect(statSync(file).mode & 0o777).toBe(0o660);
	});

	// A file size limit of 0 makes every write fail the way a full disk does, without needing a full disk.
	test.skipIf(process.platform === "win32")("leaves the old file as it was when writing fails", () => {
		const source = new URL("../src/utils/replace-file.ts", import.meta.url).href;
		const script = `
			import { replaceFileSync } from ${JSON.stringify(source)};
			try {
				replaceFileSync(process.argv[1], "new");
				console.log("written");
			} catch (error) {
				console.log(error.code);
			}`;

		const output = execFileSync(
			"sh",
			["-c", 'ulimit -f 0; exec "$0" "$@"', process.execPath, "--input-type=module", "-e", script, file],
			{ encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] },
		);

		expect(output.trim()).toBe("EFBIG");
		expect(readFileSync(file, "utf8")).toBe("old content");
		expect(readdirSync(dir)).toEqual(["data.json"]);
	});
});
