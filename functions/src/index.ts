/**
 * Import function triggers from their respective submodules:
 *
 * import {onCall} from "firebase-functions/v2/https";
 * import {onDocumentWritten} from "firebase-functions/v2/firestore";
 *
 * See a full list of supported triggers at https://firebase.google.com/docs/functions
 */

import {defineSecret} from 'firebase-functions/params';
import {enableFirebaseTelemetry} from '@genkit-ai/firebase';
import {googleAI} from '@genkit-ai/google-genai';
import {genkit, z} from 'genkit';
import {
  CONCIERGE_AGENT_PROMPT,
  DAY_TRIP_AGENT_PROMPT,
  FOODIE_AGENT_PROMPT,
  TRANSPORT_AGENT_PROMPT,
  WEEKEND_GUIDE_AGENT_PROMPT,
} from './system-prompt';
import {onCall, onCallGenkit} from 'firebase-functions/https';

const GEMINI_API_KEY = defineSecret('GEMINI_API_KEY');
const MAPS_API_KEY = defineSecret('MAPS_API_KEY');
const MAPS_API_KEY_DEV = defineSecret('MAPS_API_KEY_DEV');

// Detect if the function is running in the Firebase Emulator Suite.
const isEmulated = process.env.FUNCTIONS_EMULATOR === 'true' || process.env.NODE_ENV === 'development';

enableFirebaseTelemetry();

// Configure Genkit
const ai = genkit({
  plugins: [googleAI({apiKey: process.env.GEMINI_API_KEY})],
  model: googleAI.model('gemini-3.1-flash-lite', {contextCache: true}),
});

function isRetryableModelError(error: unknown): boolean {
  if (!error || typeof error !== 'object') {
    return false;
  }

  const candidate = error as {status?: string; code?: number};
  return candidate.status === 'UNAVAILABLE' || candidate.status === 'RESOURCE_EXHAUSTED' || candidate.code === 429 || candidate.code === 503;
}

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function generateWithRetry(
  options: Parameters<typeof ai.generate>[0]
): Promise<Awaited<ReturnType<typeof ai.generate>>> {
  const delays = [0, 1000, 2000];
  let lastError: unknown;

  for (const delayMs of delays) {
    if (delayMs > 0) {
      await sleep(delayMs);
    }

    try {
      return await ai.generate(options);
    } catch (error) {
      lastError = error;
      if (!isRetryableModelError(error) || delayMs === delays[delays.length - 1]) {
        throw error;
      }

      console.warn('Transient AI upstream error, retrying request.');
    }
  }

  throw lastError;
}

const GENKIT_FUNCTION_CONFIG = {
  secrets: [GEMINI_API_KEY],
  region: 'africa-south1',
  cors: isEmulated
    ? true
    : [
        'http://localhost:4200',
        'http://localhost:5001',
        /^https:\/\/agents-concierge(--[a-z0-9-]+)?\.web\.app$/,
      ],
};

// Schema for a single conversation message passed from the client
const conversationMessageSchema = z.object({
  role: z.enum(['user', 'model']),
  content: z.string(),
});

type ConversationMessage = z.infer<typeof conversationMessageSchema>;

// Schema for the concierge agent response
const conciergeResponseSchema = z.object({
  text: z.string(),
  mapsWidgetToken: z.string().optional(),
});

/** Converts client-side history into Genkit MessageData parts. */
function toGenkitMessages(history: ConversationMessage[]) {
  return history.map((msg) => ({
    role: msg.role as 'user' | 'model',
    content: [{text: msg.content}],
  }));
}

export const _dayTripAgentToolLogic = ai.defineTool(
  {
    name: 'dayTripAgentTool',
    description: 'Assists with planning day trips',
    inputSchema: z.object({
      input: z.string(),
      history: z.array(conversationMessageSchema).optional(),
    }),
    outputSchema: z.string(),
  },
  async ({input, history}) => {
    let response;
    try {
      response = await generateWithRetry({
        system: DAY_TRIP_AGENT_PROMPT,
        messages: [
          ...toGenkitMessages(history ?? []),
          {role: 'user', content: [{text: input}]},
        ],
        config: {
          googleSearchRetrieval: {},
        },
      });
    } catch (error) {
      if (isRetryableModelError(error)) {
        return 'The AI service is temporarily busy. Please try your request again in a moment.';
      }

      throw error;
    }

    if (!response.text) {
      throw new Error(`No output from AI. Finish reason: ${response.finishReason}, message: ${response.finishMessage}`);
    }

    return response.text;
  }
);

export const _foodieAgentToolLogic = ai.defineTool(
  {
    name: 'foodieAgentTool',
    description: "Assist with finding the best restaurants based on the user's request",
    inputSchema: z.object({
      input: z.string(),
      history: z.array(conversationMessageSchema).optional(),
    }),
    outputSchema: z.string(),
  },
  async ({input, history}) => {
    let response;
    try {
      response = await generateWithRetry({
        system: FOODIE_AGENT_PROMPT,
        messages: [
          ...toGenkitMessages(history ?? []),
          {role: 'user', content: [{text: input}]},
        ],
        config: {
          googleSearchRetrieval: {},
        },
      });
    } catch (error) {
      if (isRetryableModelError(error)) {
        return 'The AI service is temporarily busy. Please try your request again in a moment.';
      }

      throw error;
    }

    if (!response.text) {
      throw new Error(`No output from AI. Finish reason: ${response.finishReason}, message: ${response.finishMessage}`);
    }

    return response.text;
  }
);

export const _weekendGuideAgentToolLogic = ai.defineTool(
  {
    name: 'weekendGuideAgentTool',
    description: 'Assists in finding interesting events, concerts, festivals, and activities happening on a specific weekend',
    inputSchema: z.object({
      input: z.string(),
      history: z.array(conversationMessageSchema).optional(),
    }),
    outputSchema: z.string(),
  },
  async ({input, history}) => {
    let response;
    try {
      response = await generateWithRetry({
        system: WEEKEND_GUIDE_AGENT_PROMPT,
        messages: [
          ...toGenkitMessages(history ?? []),
          {role: 'user', content: [{text: input}]},
        ],
        config: {
          googleSearchRetrieval: {},
        },
      });
    } catch (error) {
      if (isRetryableModelError(error)) {
        return 'The AI service is temporarily busy. Please try your request again in a moment.';
      }

      throw error;
    }

    if (!response.text) {
      throw new Error(`No output from AI. Finish reason: ${response.finishReason}, message: ${response.finishMessage}`);
    }

    return response.text;
  }
);

export const _findAndNavigateAgentToolLogic = ai.defineTool(
  {
    name: 'findAndNavigateAgentTool',
    description: 'Assists with finding the best routes and transportation options',
    inputSchema: z.object({
      input: z.string(),
      history: z.array(conversationMessageSchema).optional(),
    }),
    outputSchema: z.object({
      text: z.string(),
      mapsWidgetToken: z.string().optional(),
    }),
  },
  async ({input, history}) => {
    let response;
    try {
      response = await generateWithRetry({
        system: TRANSPORT_AGENT_PROMPT,
        messages: [
          ...toGenkitMessages(history ?? []),
          {role: 'user', content: [{text: input}]},
        ],
        config: {
          tools: [
            {
              googleMaps: {enableWidget: true}
            }
          ]
        },
      });
    } catch (error) {
      if (isRetryableModelError(error)) {
        return {
          text: 'The AI service is temporarily busy. Please try your request again in a moment.',
          mapsWidgetToken: undefined,
        };
      }

      throw error;
    }

    if (!response.text) {
      throw new Error(`No output from AI. Finish reason: ${response.finishReason}, message: ${response.finishMessage}`);
    }

    const mapsWidgetToken = (response.custom as any)
      ?.candidates?.[0]
      ?.groundingMetadata
      ?.googleMapsWidgetContextToken as string | undefined;

    return {text: response.text, mapsWidgetToken};
  }
);

export const _conciergeAgentLogic = ai.defineFlow(
  {
    name: 'conciergeAgentFlow',
    inputSchema: z.object({
      input: z.string(),
      history: z.array(conversationMessageSchema).optional(),
    }),
    outputSchema: conciergeResponseSchema,
  },
  async ({input, history}) => {
    let response;
    try {
      response = await generateWithRetry({
        system: CONCIERGE_AGENT_PROMPT,
        messages: [
          ...toGenkitMessages(history ?? []),
          {role: 'user', content: [{text: input}]},
        ],
        tools: [
          _dayTripAgentToolLogic,
          _foodieAgentToolLogic,
          _weekendGuideAgentToolLogic,
          _findAndNavigateAgentToolLogic,
        ],
      });
    } catch (error) {
      if (isRetryableModelError(error)) {
        return {
          text: 'The AI service is temporarily busy right now. Please try again in a moment.',
          mapsWidgetToken: undefined,
        };
      }

      throw error;
    }

    // When tools are used, the response may not have output but will have text
    const resultText = response.text || (typeof response.output === 'string' ? response.output : response.output?.text);

    if (!resultText) {
      throw new Error(`No output from AI. Finish reason: ${response.finishReason}, message: ${response.finishMessage}`);
    }

    // Extract the maps widget token if the find-and-navigate tool was used
    let mapsWidgetToken: string | undefined;

    for (const msg of response.messages) {
      if (msg.role === 'tool') {
        for (const part of msg.content) {
          if (part.toolResponse?.name === 'findAndNavigateAgentTool') {
            const toolOutput = part.toolResponse.output;
            if (typeof toolOutput === 'object' && toolOutput !== null) {
              mapsWidgetToken = (toolOutput as any).mapsWidgetToken;
              break;
            }
          }
        }
      }
      if (mapsWidgetToken) break;
    }

    return {text: resultText, mapsWidgetToken};
  }
);

export const conciergeAgentFlow = onCallGenkit(GENKIT_FUNCTION_CONFIG, _conciergeAgentLogic);

export const loadGoogleMaps = onCall(
  {
    ...GENKIT_FUNCTION_CONFIG,
    secrets: [MAPS_API_KEY, MAPS_API_KEY_DEV],
  },
  (request) => {
    // Determine the environment based on the request origin
    const origin = request.rawRequest.get('origin') || '';
    const isPRPreview = /^https:\/\/agents-concierge--pr[a-z0-9-]+\.web\.app$/.test(origin);
    const isLocalhost = origin.includes('localhost') || origin.includes('127.0.0.1');
    const devKey = MAPS_API_KEY_DEV.value()?.trim();
    const prodKey = MAPS_API_KEY.value()?.trim();

    if (isPRPreview || isLocalhost) {
      return {key: devKey || prodKey};
    }

    return {key: prodKey};
  }
);
