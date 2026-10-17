export const meta = {
  name: 'otr-swarm-round',
  description: 'Judge the replayed regression set, write the right reply for every bad one, and explore new callers',
  phases: [
    { title: 'Judge', detail: 'one judge per slice of replayed conversations; grades every reply and writes the correction' },
    { title: 'Explore', detail: 'new kinds of callers, judged the same way; they join the regression set' },
  ],
}

const ROOTDIR = 'C:\\Users\\yash.chaudhary\\Desktop\\callai'
const ROUND = (args && args.round) || 0
const SLICES = (args && args.slices) || 6
const WEAK = (args && args.weak) || []
const EXPLORE = (args && args.explore) || false   // explorers cost tokens: off unless asked
const MODEL = (args && args.model) || 'sonnet'      // judges: the cheaper model (user asked to save tokens)

const CORRECTION = {
  type: 'object',
  properties: {
    type: { type: 'string', enum: ['kb_line', 'new_line'] },
    case: { type: 'string' },
    text: { type: 'string' },
    kb_fact: { type: 'string', description: 'new_line only: exact copy-paste quote (6+ words) from --show-case output' },
  },
  required: ['type', 'case', 'text'],
}
const TURN = {
  type: 'object',
  properties: {
    caller: { type: 'string' }, agent: { type: 'string' }, kb_case: { type: 'string' },
    verdict: { type: 'string', enum: ['good', 'weak', 'wrong', 'lame'] },
    why: { type: 'string' },
    correction: CORRECTION,
  },
  required: ['caller', 'agent', 'kb_case', 'verdict', 'why'],
}
const SCHEMA = {
  type: 'object',
  properties: {
    area: { type: 'string' },
    conversations: {
      type: 'array',
      items: {
        type: 'object',
        properties: { id: { type: 'string' }, expected_case: { type: 'string' }, turns: { type: 'array', items: TURN },
                      problem: { type: 'string' }, fix_hint: { type: 'string' } },
        required: ['expected_case', 'turns', 'problem', 'fix_hint'],
      },
    },
    top_issues: { type: 'array', items: { type: 'string' }, description: 'the 3-5 most common failure patterns you saw' },
    summary: { type: 'string' },
  },
  required: ['area', 'conversations', 'top_issues', 'summary'],
}

const TOOLS = `TOOLS (Bash, working directory ${ROOTDIR}; always prefix with PYTHONIOENCODING=utf-8):
  python scripts/agent_probe.py --show-case CASE-ID     -> the KB's ground truth for a case (resolution, model dialogue, do-not-say)
  python scripts/agent_probe.py --lines CASE-ID         -> the EXACT approved lines the bot can say for that case (K1, K2, ...) and the KB-wide lines (G1..G6)
  python scripts/agent_probe.py --find word1 word2      -> KB cases whose title/intent contain all the words
  python scripts/agent_probe.py --turns "turn 1" "turn 2"   -> talk to the bot (one fresh conversation)`

const RULES = `HOW TO JUDGE each bot reply (be strict, judge what a good human agent would say at that moment):
  good  = right topic AND directly useful for what the caller just said, consistent with the KB
  weak  = right topic but does not answer what was asked (asks for a detail already given, gives an unrelated line of the right case, skips the question)
  wrong = wrong case/topic, or contradicts the KB
  lame  = generic filler, repeats itself, or ignores the caller
FOR EVERY reply that is NOT good, write the CORRECTION = what the bot should have said:
  - Prefer type "kb_line": run --lines for the right case and copy 1 or 2 lines EXACTLY, character for character (join two lines with one space). The KB-wide lines G1..G6 count as kb_line too.
  - Only if no approved line fits but the KB facts (--show-case) contain the answer: type "new_line" = one or two short spoken Hinglish sentences in the KB's own style (male first person: "main ... raha hoon"), stating ONLY that fact, no number unless it is in the fact; put an exact copy-paste quote (6+ words) of the supporting KB text in "kb_fact".
  - If the KB has nothing on it, the correction is the escalation line G3 or G6 (kb_line).
  - "case" = the KB case id the correction belongs to (for G lines: the case the call is about).
Cache what you look up: many conversations share cases.`

function judgePrompt(k) {
  return `You are a strict QA judge for a Hindi/Hinglish phone helpline bot (UPESSC "myOTR" exam-registration portal, Uttar Pradesh). The bot only speaks approved knowledge-base (KB) lines; an LLM chooses which. Your job: grade every bot reply in your slice of replayed conversations and write the correct reply for every bad one. These corrections are fed back into the bot, so they must be exact.

YOUR SLICE: ${ROOTDIR}\\out\\swarm\\round_${ROUND}\\slice_${k}.jsonl  (read it with the Read tool; one conversation per line: id, area, expected_case (a tester's guess, verify it), turns[{caller, agent, kb_case, source}])

${TOOLS}

${RULES}

Return EVERY conversation of the slice with EVERY turn graded (keep the conversation id). Do not edit or create files. Up to about 40 tool calls.`
}

function explorePrompt(k) {
  const focus = WEAK.length ? `Focus on these weak spots from the last round: ${WEAK.join('; ')}.` : ''
  const persona = k === 0
    ? 'callers whose problems were never tested before: e.g. a parent calling for a child, scribe/PwD needs, admit card, exam centre, result questions, name change after marriage, multiple exams at once, someone who mixes Hindi and English mid-sentence'
    : 'difficult conversation styles: a caller who gives all details in the first long turn, one who answers every question with one word, one who corrects themselves ("nahi nahi, matlab..."), one who asks two questions at once, one who gets angry, one who keeps asking "aur kuch?" at the end'
  return `You are an explorer QA tester for a Hindi/Hinglish phone helpline bot (UPESSC "myOTR" exam-registration portal). Invent NEW kinds of callers the bot has not seen, talk to it, and judge every reply with corrections. ${focus}

YOUR CALLERS: ${persona}.

${TOOLS}

Write caller turns the way real callers speak (romanised Hinglish), avoid double quotes inside a turn. Run 5 conversations of 3-4 turns with realistic follow-ups.

${RULES}

Return every conversation with every turn graded. Do not edit or create files. Up to about 50 tool calls.`
}

phase('Judge')
const judged = parallel(Array.from({ length: SLICES }, (_, k) => () =>
  agent(judgePrompt(k), { label: `judge:${k}`, phase: 'Judge', schema: SCHEMA, model: MODEL })))
phase('Explore')
const explored = !EXPLORE ? Promise.resolve([]) : parallel([0, 1].map(k => () =>
  agent(explorePrompt(k), { label: `explore:${k}`, phase: 'Explore', schema: SCHEMA })))
const all = [...(await judged), ...(await explored)].filter(Boolean)
let total = 0, good = 0
for (const r of all) for (const c of r.conversations) for (const t of c.turns) { total++; if (t.verdict === 'good') good++ }
log(`round ${ROUND}: ${total} replies judged, good ${good} (${Math.round(100 * good / Math.max(1, total))}%)`)
return { round: ROUND, total, good, results: all }
