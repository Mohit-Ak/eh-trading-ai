# PROMPTS — eh-trading-ai

Source: Mohit manually extracted prompts from three X threads (2026-02-04).

These prompts are intended to be used for **structured feature extraction** and **research workflows**. For trading automation, we should convert outputs into **JSON features with citations** (evidence spans) and then backtest.

---

## 1) @lazukars — “20 Grok prompts for real-time stock sentiment analysis on X” (Feb 2, 2026)

1. **Real-Time Sentiment Pulse**
   - “Analyze X discussions about [$TICKER / COMPANY] from the last 24–48 hours. Classify sentiment (bullish / neutral / bearish) and explain why sentiment is shifting.”

2. **Sudden Attention Spike Detector**
   - “Find stocks that saw a sudden spike in mentions on X in the last 12 hours, excluding major news outlets. Focus on organic chatter, not headlines.”

3. **Retail Before Institutions**
   - “Identify stocks where retail traders are accumulating before any analyst upgrades or institutional reports.”

4. **Narrative Change Tracker**
   - “Track how the narrative around [$TICKER] has changed over the last 30 days. What are people saying now that they weren’t saying before?”

5. **Influencer Accumulation Signal**
   - “Detect when respected traders, operators, or domain experts start mentioning a stock repeatedly without hyping it.”

6. **Bear-to-Bull Flip Alert**
   - “Find stocks where historically bearish accounts recently turned neutral or bullish. Highlight exact language changes.”

7. **Hidden Catalyst Discovery**
   - “Scan X for subtle mentions of upcoming catalysts (contracts, regulation changes, pilots, partnerships) that are not in mainstream news.”

8. **Insider Language Pattern Scan**
   - “Analyze posts from employees, ex-employees, or contractors casually referencing their company’s momentum or workload.”

9. **Volume Without News**
   - “Identify stocks with unusual trading volume today but no major news. Cross-check with X sentiment for possible early explanations.”

10. **Sector Rotation Early Signal**
   - “Detect early chatter suggesting capital rotating into a specific sector before ETFs or analysts mention it. Rotations start on X, not Bloomberg.”

11. **Earnings Whisper Analysis**
   - “Analyze pre-earnings discussions on X to extract ‘whisper numbers’ and expectations versus consensus.”

12. **Crowded Trade Exit Signal**
   - “Find stocks where bullish sentiment is becoming repetitive, meme-like, or overly confident.”

13. **Small-Cap Smart Money Trail**
   - “Identify small-cap stocks being discussed by hedge fund analysts, ex-bankers, or finance PhDs on X.”

14. **Fear Compression Scan**
   - “Find stocks where fear-driven language is declining even though price hasn’t moved yet.”

15. **Macro-to-Micro Translation**
   - “Translate current macro events into specific stocks that might benefit before the connection becomes obvious.”

16. **Management Credibility Signal**
   - “Analyze CEO or CFO posts for changes in tone, confidence, or specificity over time.”

17. **Early Meme Formation Detector**
   - “Identify stocks transitioning from serious discussion to early meme language but still low market cap.”

18. **Regulatory Tailwind Radar**
   - “Scan policy, legal, or regulatory discussions on X that could quietly favor specific companies.”

19. **Global Edge Finder**
   - “Track non-US accounts discussing US stocks before US traders notice.”

20. **Future Price Path Simulation**
   - “Based on current sentiment, narratives, and catalysts, simulate 3 possible price paths for [$TICKER] over the next 3–6 months.”

---

## 2) @RebellioMarket (Feb 2, 2026)

- No AI/prompt content in the thread.
- Content described as a technical trading breakdown: using **Exponential Moving Averages (EMAs)** as context (not signals), with rules for entries, exits, and trend phases.

---

## 3) @aigleeson — “5 Gemini prompts for deep market research & simulation” (Dec 22, 2025)

1. **The Market Map Prompt**
   - “Give me a complete market map for [industry]. Break it into segments, sub segments, customer profiles, top players, pricing models, and emerging gaps. Highlight where new entrants have the highest odds of success.”

2. **The Competitor Autopsy Prompt**
   - “Analyze the top 5 competitors in [space]. Break down their features, pricing, positioning, value props, moat, weaknesses, customer complaints, and hidden advantages. Summarize as if you’re preparing a strategy memo for a CEO.”

3. **The Customer Truth Prompt**
   - “Scan Reddit, Twitter, Amazon reviews, G2, and niche communities for real customer complaints about [topic]. Group into themes. Tell me the 5 pains people actually feel and how they describe them in their own words.”

4. **The Opportunity Finder Prompt**
   - “Based on the market map, competitor analysis, and customer complaints above, identify the 10 highest leverage opportunities in this space. Rank them by difficulty, demand, and speed to revenue. Explain which one a new founder should pursue first and why.”

5. **The Validation Playbook Prompt**
   - “Create a validation plan for this idea: [your idea]. Give me key hypotheses, assumptions, tests, fast experiments, fake door ideas, and the signals that prove or kill the idea.”

---

## How we should use these in our pipeline (recommended)

### A) Trading text → JSON features (no hallucinations)
When we run any of these prompts, we’ll enforce a schema like:

```json
{
  "ts": "...",
  "symbol": "...",
  "source": "x|edgar|rss|...",
  "features": {
    "sentiment": "bullish|neutral|bearish",
    "sentiment_score": 0.0,
    "attention_spike": true,
    "catalyst_type": ["contract", "regulatory", "earnings", "..."],
    "confidence": 0.0
  },
  "evidence": [
    {"quote": "...", "url": "..."}
  ]
}
```

Then we backtest whether those features improve prediction vs price-only.

### B) Product/industry research prompts
The @aigleeson prompts are great for building sector maps and competitor memos, but they’re less directly “signal-like.” We’ll keep them for research notes and idea generation.
