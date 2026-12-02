import { assert } from "chai";
import type { callLLMStream } from "../src/utils/llmClient";
import type {
  ReaderCompletion,
  ReaderCompletionOptions,
} from "../src/shared/readerCompletion";
import { createClaudeBridgeCompletion } from "../src/claudeCode/structuredCompletion";
import type { InlineAskModelTarget } from "../src/modules/contextPanel/selectionPrompt/inlineAskModel";
import {
  buildInlineAskAreaContext,
  createInlineAskTurnRunner,
  INLINE_ASK_AREA_SYSTEM_MESSAGE,
  INLINE_ASK_SYSTEM_MESSAGE,
} from "../src/modules/contextPanel/selectionPrompt/inlineAskRequest";
import { getInlineAskAreaQuickPrompts } from "../src/modules/contextPanel/selectionPrompt/inlineAskPrompts";

/**
 * Inline Ask on a boxed region: the context text, the picture riding the
 * Claude bridge call, and the refusal on every other model. Pure request
 * code; the bridge completion is a fake.
 */

const BRIDGE_TARGET: InlineAskModelTarget = {
  source: "claude_bridge",
  model: "sonnet",
  providerLabel: "Claude Code",
  displayLabel: "sonnet",
};

const API_TARGET: InlineAskModelTarget = {
  source: "sidebar",
  entryId: "a",
  model: "model-a",
  apiBase: "https://workflow-inline-ask-area.invalid/v1",
  apiKey: "key",
  authMode: "api_key",
  providerProtocol: "openai_chat_compat",
  providerLabel: "Workflow provider",
  displayLabel: "model-a",
};

const PICTURE = "data:image/png;base64,AAAA";

describe("workflow: Inline Ask boxed region context", function () {
  it("names the paper and the page", function () {
    assert.equal(
      buildInlineAskAreaContext({
        paper: { title: "A study", firstCreator: "Lee", year: "2024" },
        pageLabel: "3",
      }),
      "Paper: A study (Lee, 2024)\n\nThe attached image shows the boxed region on page 3.",
    );
  });

  it("leaves out what it does not know", function () {
    assert.equal(
      buildInlineAskAreaContext({ paper: null }),
      "The attached image shows the boxed region.",
    );
  });

  it("offers fixed prompts about a picture, not a passage", function () {
    const prompts = getInlineAskAreaQuickPrompts((text) => text);
    assert.deepEqual(
      prompts.map((prompt) => prompt.id),
      ["area-describe", "area-explain", "area-values"],
    );
    assert.notInclude(INLINE_ASK_AREA_SYSTEM_MESSAGE, "selected a passage");
  });
});

describe("workflow: Inline Ask boxed region turn", function () {
  type BridgeCall = { prompt: string; options: ReaderCompletionOptions };

  function createRunner(
    target: InlineAskModelTarget,
    complete: ReaderCompletion,
    getImages: () => Promise<string[]>,
  ) {
    const directCalls: unknown[] = [];
    const runner = createInlineAskTurnRunner({
      getModel: () => ({ target }),
      getContext: () => Promise.resolve("CONTEXT"),
      getImages,
      systemMessage: INLINE_ASK_AREA_SYSTEM_MESSAGE,
      imagesNeedBridgeMessage: "needs the bridge",
      completeWithBridge: complete,
      call: (async (...args: unknown[]) => {
        directCalls.push(args);
        throw new Error("The direct chat path must not run");
      }) as unknown as typeof callLLMStream,
    });
    return { runner, directCalls };
  }

  it("sends the picture and the picture system message to the bridge", async function () {
    const bridgeCalls: BridgeCall[] = [];
    const { runner } = createRunner(
      BRIDGE_TARGET,
      async (prompt, options) => {
        bridgeCalls.push({ prompt, options });
        return { text: "A bar chart." };
      },
      async () => [PICTURE],
    );

    const result = await runner({
      prompt: "What is this?",
      history: [],
      signal: new AbortController().signal,
      onDelta: () => undefined,
    });

    assert.deepEqual(result, { text: "A bar chart." });
    assert.lengthOf(bridgeCalls, 1);
    assert.equal(bridgeCalls[0].prompt, "CONTEXT\n\nUser: What is this?");
    assert.deepEqual(bridgeCalls[0].options.images, [PICTURE]);
    assert.deepEqual(bridgeCalls[0].options.systemMessages, [
      INLINE_ASK_AREA_SYSTEM_MESSAGE,
    ]);
  });

  it("reads the picture once and resends it with a follow-up", async function () {
    let reads = 0;
    const sentImages: Array<string[] | undefined> = [];
    const { runner } = createRunner(
      BRIDGE_TARGET,
      async (_prompt, options) => {
        sentImages.push(options.images);
        return { text: "ok" };
      },
      async () => {
        reads += 1;
        return [PICTURE];
      },
    );
    const turn = {
      history: [],
      signal: new AbortController().signal,
      onDelta: () => undefined,
    };

    await runner({ prompt: "First", ...turn });
    await runner({ prompt: "Second", ...turn });

    assert.equal(reads, 1);
    assert.deepEqual(sentImages, [[PICTURE], [PICTURE]]);
  });

  it("refuses a picture on a model that is not the Claude bridge", async function () {
    let bridgeRan = false;
    const { runner, directCalls } = createRunner(
      API_TARGET,
      async () => {
        bridgeRan = true;
        return { text: "no" };
      },
      async () => [PICTURE],
    );

    const result = await runner({
      prompt: "What is this?",
      history: [],
      signal: new AbortController().signal,
      onDelta: () => undefined,
    });

    assert.deepEqual(result, { text: "", errorMessage: "needs the bridge" });
    assert.isFalse(bridgeRan);
    assert.deepEqual(directCalls, []);
  });

  it("keeps the passage message and sends no images for a text card", async function () {
    const bridgeCalls: BridgeCall[] = [];
    const runner = createInlineAskTurnRunner({
      getModel: () => ({ target: BRIDGE_TARGET }),
      getContext: () => Promise.resolve("CONTEXT"),
      completeWithBridge: async (prompt, options) => {
        bridgeCalls.push({ prompt, options });
        return { text: "ok" };
      },
    });

    await runner({
      prompt: "Hi",
      history: [],
      signal: new AbortController().signal,
      onDelta: () => undefined,
    });

    assert.deepEqual(bridgeCalls[0].options.systemMessages, [
      INLINE_ASK_SYSTEM_MESSAGE,
    ]);
    assert.notProperty(bridgeCalls[0].options, "images");
  });
});

describe("workflow: Claude bridge completion with pictures", function () {
  function fakeBridge(capabilities: string[]) {
    const posted: Array<Record<string, unknown>> = [];
    const fetchImpl = (async (url: string, init?: { body?: string }) => {
      if (url.endsWith("/healthz")) {
        return { ok: true, status: 200, json: async () => ({ capabilities }) };
      }
      posted.push(JSON.parse(init?.body || "{}"));
      return { ok: true, status: 200, json: async () => ({ text: "ok" }) };
    }) as unknown as typeof fetch;
    const complete = createClaudeBridgeCompletion({
      bridgeUrl: () => "http://bridge.invalid",
      fetchImpl,
    });
    return { complete, posted };
  }

  it("sends the pictures when the bridge advertises them", async function () {
    const { complete, posted } = fakeBridge([
      "structured_completion_v1",
      "structured_completion_images_v1",
    ]);

    await complete("Look", { model: "sonnet", images: [PICTURE] });

    assert.lengthOf(posted, 1);
    assert.deepEqual(posted[0].images, [PICTURE]);
  });

  it("refuses pictures when the bridge predates them", async function () {
    const { complete, posted } = fakeBridge(["structured_completion_v1"]);

    let failure = "";
    try {
      await complete("Look", { model: "sonnet", images: [PICTURE] });
    } catch (error) {
      failure = String(error);
    }

    assert.include(failure, "structured_completion_images_v1");
    assert.deepEqual(posted, []);
  });

  it("sends no images field for a text-only call", async function () {
    const { complete, posted } = fakeBridge(["structured_completion_v1"]);

    await complete("Hi", { model: "sonnet" });

    assert.notProperty(posted[0], "images");
  });
});
