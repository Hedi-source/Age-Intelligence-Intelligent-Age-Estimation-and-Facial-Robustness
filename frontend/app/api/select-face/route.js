import { forwardPrediction } from "../prediction-proxy.js";
export const runtime = "nodejs";
export function POST(request) { return forwardPrediction(request, "/api/v1/select-face"); }
