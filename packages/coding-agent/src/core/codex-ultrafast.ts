import { createHash } from "node:crypto";
import type { Model } from "@earendil-works/pi-ai";
import { hostCodex, requestHostCodex } from "./host-codex.ts";
import type { ModelRuntime } from "./model-runtime.ts";

const catalogUrl = "https://chatgpt.com/backend-api/codex/models?client_version=999.0.0";
const catalogs = new WeakMap<ModelRuntime, { account: string; until: number; models: Promise<Set<string>> }>();

function officialEndpoint(baseUrl: string): boolean {
	return /^https:\/\/chatgpt\.com(?::443)?\/backend-api(?:\/codex(?:\/responses)?)?\/?$/.test(baseUrl);
}

export function ultrafastModels(data: unknown): Set<string> {
	const ids = new Set<string>();
	if (!data || typeof data !== "object" || !("models" in data) || !Array.isArray(data.models)) return ids;
	for (const model of data.models) {
		if (typeof model?.slug !== "string") continue;
		if (
			(Array.isArray(model.service_tiers) &&
				model.service_tiers.some((tier: { id?: string }) => tier?.id === "ultrafast")) ||
			(Array.isArray(model.additional_speed_tiers) && model.additional_speed_tiers.includes("ultrafast"))
		)
			ids.add(model.slug);
	}
	return ids;
}

// The UI and request hook share an account-scoped lookup. Never infer a paid tier from a model name.
export async function supportsCodexUltrafast(runtime: ModelRuntime, model: Model<any> | undefined): Promise<boolean> {
	if (
		model?.provider !== "openai-codex" ||
		model.api !== "openai-codex-responses" ||
		!officialEndpoint(model.baseUrl) ||
		!runtime.isUsingOAuth(model.provider) ||
		process.env.PI_OFFLINE !== undefined
	)
		return false;
	try {
		const signal = AbortSignal.timeout(4000);
		const auth = hostCodex
			? { apiKey: await requestHostCodex(runtime, signal), baseUrl: undefined }
			: (await runtime.getAuth(model.provider, { signal }))?.auth;
		if (!auth?.apiKey || (auth.baseUrl && !officialEndpoint(auth.baseUrl))) return false;
		const claims = JSON.parse(Buffer.from(auth.apiKey.split(".")[1], "base64url").toString("utf8"));
		const account = claims?.["https://api.openai.com/auth"]?.chatgpt_account_id;
		if (typeof account !== "string" || !account) return false;
		const subject = createHash("sha256").update(auth.apiKey).digest("hex");
		let entry = catalogs.get(runtime);
		if (!entry || entry.account !== subject || entry.until <= Date.now()) {
			const models = fetch(catalogUrl, {
				headers: { Authorization: `Bearer ${auth.apiKey}`, "ChatGPT-Account-Id": account, originator: "pi" },
				redirect: "error",
				signal,
			}).then(async (res) => {
				if (!res.ok) throw new Error("Catalog unavailable");
				return ultrafastModels(await res.json());
			});
			entry = { account: subject, until: Date.now() + 300_000, models };
			catalogs.set(runtime, entry);
			const pending = entry;
			void models.catch(() => {
				pending.until = Date.now() + 30_000;
			});
		}
		return (await entry.models).has(model.id);
	} catch {
		return false;
	}
}
