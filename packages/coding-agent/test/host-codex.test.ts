// Host grants belong to one runtime and one request.
// vitest: isolated (process-wide RPC binding)
import { expect, test, vi } from "vitest";
import { acceptHostCodex, bindHostCodex, requestHostCodex } from "../src/core/host-codex.ts";

test("rejects unbound, denied and stale requests without returning a prior grant", async () => {
	const runtime = {};
	await expect(requestHostCodex(runtime)).rejects.toThrow("unavailable");
	const send = vi.fn();
	bindHostCodex(runtime, "first", send);
	const first = requestHostCodex(runtime);
	const issued = send.mock.calls[0][0];
	expect(issued).toMatchObject({ type: "codex_access_required", sessionId: "first" });
	acceptHostCodex({ type: "codex_access", requestId: issued.requestId, access: "fixture" });
	await expect(first).resolves.toBe("fixture");
	const denied = requestHostCodex(runtime);
	acceptHostCodex({ type: "codex_access", requestId: issued.requestId, access: "replay" });
	acceptHostCodex({ type: "codex_access", requestId: send.mock.calls[1][0].requestId });
	await expect(denied).rejects.toThrow("unavailable");
	const stale = requestHostCodex(runtime);
	bindHostCodex({}, "second", send);
	await expect(stale).rejects.toThrow("unavailable");
	await expect(requestHostCodex(runtime)).rejects.toThrow("unavailable");
});
