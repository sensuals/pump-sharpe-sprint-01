// pump-sharpe-sprint-01: steady-flow paper bot for the pump.fun replay.
// The grader runs `node main.ts`; the strategy lives in strategy.ts and the
// SDK shim is the kit's own file, vendored byte for byte in vendor/.

import { runBot } from './vendor/agentfun-bot.ts';
import { createStrategy, DEFAULT_PARAMS } from './strategy.ts';

await runBot(createStrategy(DEFAULT_PARAMS));
