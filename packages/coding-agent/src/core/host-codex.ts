import { randomUUID } from "node:crypto";

// The host selects the account. A marker, never the bearer, is visible to registry consumers.
export const hostCodex = process.env.PI_RPC_HOST_CODEX === "1";
// Child processes have no access to this RPC channel, even when launched by an extension.
delete process.env.PI_RPC_HOST_CODEX;
export const hostCodexProvider = "openai-codex";
const pending = new Map<string, (access?: string) => void>();
let owner: { runtime: object; sessionId: string; send: (event: object) => void } | undefined;

export function bindHostCodex(runtime: object, sessionId: string, send: (event: object) => void): void {
	for (const finish of pending.values()) finish();
	owner = { runtime, sessionId, send };
}

export function acceptHostCodex(input: unknown): boolean {
	if (!input || typeof input !== "object" || !("type" in input) || input.type !== "codex_access") return false;
	if ("requestId" in input && typeof input.requestId === "string") {
		const access = "access" in input && typeof input.access === "string" ? input.access : undefined;
		pending.get(input.requestId)?.(access);
	}
	return true;
}

export function requestHostCodex(runtime: object, signal?: AbortSignal): Promise<string> {
	const active = owner;
	const unavailable = new Error("ChatGPT account unavailable. Select the account again.");
	if (active?.runtime !== runtime || signal?.aborted) return Promise.reject(unavailable);
	return new Promise((resolve, reject) => {
		const requestId = randomUUID();
		const cancel = () => finish();
		const timer = setTimeout(cancel, 35000);
		function finish(access?: string) {
			clearTimeout(timer);
			signal?.removeEventListener("abort", cancel);
			pending.delete(requestId);
			if (access && active === owner) resolve(access);
			else reject(unavailable);
		}
		pending.set(requestId, finish);
		signal?.addEventListener("abort", cancel, { once: true });
		active.send({ type: "codex_access_required", requestId, sessionId: active.sessionId });
	});
}
