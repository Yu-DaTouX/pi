/**
 * Replaces the content of an existing file without ever leaving it empty or half written when the write fails (disk
 * full, quota, I/O error). The caller holds whatever lock protects the file.
 */

import { randomBytes } from "node:crypto";
import {
	closeSync,
	fchmodSync,
	fchownSync,
	fstatSync,
	fsyncSync,
	openSync,
	readFileSync,
	realpathSync,
	renameSync,
	rmSync,
	type Stats,
	statSync,
	truncateSync,
	writeFileSync,
} from "node:fs";

const RENAME_ATTEMPTS = 10;
const RENAME_DELAY_MS = 20;

/**
 * Write `content` to a new file beside `path`, then rename it over `path`. Until the rename the old file is untouched,
 * so any failure leaves it as it was and is thrown. Mode and owner are kept, and a symlink keeps pointing at its file.
 *
 * Where the file cannot be replaced (a bind-mounted file, an owner this process may not give away, a file another
 * Windows program holds open) it is overwritten in place, and the old content is put back if that fails.
 */
export function replaceFileSync(path: string, content: string): void {
	const target = realpathSync(path);
	const stats = statSync(target);
	const temporary = `${target}.${process.pid}.${randomBytes(6).toString("hex")}.tmp`;
	let replaced: boolean;
	try {
		replaced = writeTemporary(temporary, content, stats) && renameOver(temporary, target);
	} catch (error) {
		rmSync(temporary, { force: true });
		throw error;
	}
	if (replaced) return;
	rmSync(temporary, { force: true });
	overwriteInPlace(target, content);
}

/** Returns false when the new file cannot get the old one's owner. */
function writeTemporary(temporary: string, content: string, stats: Stats): boolean {
	const fd = openSync(temporary, "wx", 0o600);
	try {
		if (process.platform !== "win32") {
			const created = fstatSync(fd);
			if (created.uid !== stats.uid || created.gid !== stats.gid) {
				try {
					fchownSync(fd, stats.uid, stats.gid);
				} catch {
					return false;
				}
			}
			// After chown, which may clear mode bits. Explicit because the mode given to open is subject to the umask.
			fchmodSync(fd, stats.mode & 0o7777);
		}
		writeFileSync(fd, content, "utf-8");
		// Some file systems report a full disk only here, and a crash must not leave a renamed but empty file.
		fsyncSync(fd);
		return true;
	} finally {
		closeSync(fd);
	}
}

/** Returns false when the target cannot be replaced by a rename. */
function renameOver(temporary: string, target: string): boolean {
	for (let attempt = 1; ; attempt++) {
		try {
			renameSync(temporary, target);
			return true;
		} catch (error) {
			const code = (error as NodeJS.ErrnoException).code;
			if (code !== "EPERM" && code !== "EACCES" && code !== "EBUSY") throw error;
			// On Windows an antivirus or indexer may hold the file open for a moment. Elsewhere waiting does not help.
			if (process.platform !== "win32" || attempt === RENAME_ATTEMPTS) return false;
			Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, RENAME_DELAY_MS);
		}
	}
}

/** Never truncates first: the old file's disk blocks stay allocated, so the old content fits back on a full disk. */
function overwriteInPlace(target: string, content: string): void {
	const previous = readFileSync(target);
	try {
		overwrite(target, Buffer.from(content, "utf-8"));
	} catch (error) {
		try {
			overwrite(target, previous);
		} catch {
			// The first error says why the write failed.
		}
		throw error;
	}
}

function overwrite(target: string, content: Buffer): void {
	writeFileSync(target, content, { flag: "r+", flush: true });
	truncateSync(target, content.length);
}
