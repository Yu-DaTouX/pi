/**
 * What an `edit` whose oldText is not in the file is told besides the failure. Models retype oldText from memory
 * and miss by indentation or a changed line; showing the closest current text lets the next attempt copy it, and
 * naming what is not the cause (a BOM, CRLF, which matching ignores) stops attempts that only change those.
 */

const MAX_OLD_LINES = 80;
const MAX_HINT_CHARS = 4000;
const CONTEXT_LINES = 2;
// Lines shorter than this (braces, blank lines) match too many places to locate a region.
const MIN_KEY_LENGTH = 3;
const LITERAL_ESCAPE = /\\u[0-9a-fA-F]{4}/;

export interface ClosestRegion {
	/** First line shown, 0-based, including context lines. */
	from: number;
	/** Line after the last line shown. */
	to: number;
	/** oldText lines that match their line in the region, ignoring indentation and runs of whitespace. */
	matched: number;
	/** Non-blank oldText lines compared. */
	total: number;
	lines: string[];
}

const squash = (line: string) => line.trim().replace(/\s+/g, " ");

/** The region of `content` that most oldText lines match at the same offsets, with context lines around it. */
export function closestRegion(content: string, oldText: string): ClosestRegion | undefined {
	const fileLines = content.split("\n");
	const wanted = oldText.replace(/\r\n?/g, "\n").split("\n").slice(0, MAX_OLD_LINES).map(squash);
	while (wanted.length > 0 && !wanted[wanted.length - 1]) wanted.pop();
	while (wanted.length > 0 && !wanted[0]) wanted.shift();
	if (wanted.length === 0) return undefined;

	const keyed = fileLines.map(squash);
	const positions = new Map<string, number[]>();
	keyed.forEach((line, index) => {
		if (line.length < MIN_KEY_LENGTH) return;
		const list = positions.get(line);
		if (list) list.push(index);
		else positions.set(line, [index]);
	});
	const starts = new Set<number>();
	wanted.forEach((line, offset) => {
		if (line.length < MIN_KEY_LENGTH) return;
		for (const index of positions.get(line) ?? []) if (index >= offset) starts.add(index - offset);
	});

	let best: { start: number; score: number } | undefined;
	for (const start of starts) {
		let score = 0;
		for (let k = 0; k < wanted.length && start + k < keyed.length; k++) {
			if (wanted[k] && keyed[start + k] === wanted[k]) score++;
		}
		if (!best || score > best.score) best = { start, score };
	}
	if (!best || best.score === 0) return undefined;
	const from = Math.max(0, best.start - CONTEXT_LINES);
	const to = Math.min(fileLines.length, best.start + wanted.length + CONTEXT_LINES);
	return { from, to, matched: best.score, total: wanted.filter(Boolean).length, lines: fileLines.slice(from, to) };
}

/**
 * The hint appended to a not-found error, or an empty string when there is nothing useful to add.
 * `content` is the file without BOM and with LF line endings, as edit matches it.
 */
export function editNotFoundHint(content: string, oldText: string, file: { bom: boolean; crlf: boolean }): string {
	const parts: string[] = [];
	const region = oldText.trim() ? closestRegion(content, oldText) : undefined;
	if (region) {
		let body = region.lines.join("\n");
		if (body.length > MAX_HINT_CHARS) body = `${body.slice(0, MAX_HINT_CHARS)}\n…`;
		let fence = "```";
		while (body.includes(fence)) fence += "`";
		parts.push(
			`Closest current text in the file (lines ${region.from + 1}-${region.to}; ${region.matched} of ${region.total} oldText lines match ignoring indentation). Copy oldText from here rather than from memory:\n${fence}\n${body}\n${fence}`,
		);
	}
	const features = [...(file.bom ? ["a UTF-8 BOM"] : []), ...(file.crlf ? ["CRLF line endings"] : [])];
	if (features.length > 0) {
		parts.push(
			`Note: this file has ${features.join(" and ")}. edit ignores those when matching (write plain newlines) and keeps them on save, so that is not why the match failed.`,
		);
	}
	if (LITERAL_ESCAPE.test(oldText)) {
		parts.push(
			"Hint: oldText contains a literal \\uXXXX escape sequence. If the file stores the actual characters, write them directly (for example 中文) instead of escapes.",
		);
	}
	return parts.join("\n");
}
