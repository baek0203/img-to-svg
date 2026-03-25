# Project Claude Instructions

## gstack
- Use the `/browse` skill from gstack for all web browsing tasks in this project.
- Never use `mcp__claude-in-chrome__*` tools.
- If gstack skills are missing/broken, run:
  - `cd .agents/skills/gstack && PATH="/home/bihsb/.bun/bin:$PATH" ./setup --host codex`

### Available gstack skills
- `/office-hours`
- `/plan-ceo-review`
- `/plan-eng-review`
- `/plan-design-review`
- `/design-consultation`
- `/review`
- `/ship`
- `/land-and-deploy`
- `/canary`
- `/benchmark`
- `/browse`
- `/qa`
- `/qa-only`
- `/design-review`
- `/setup-browser-cookies`
- `/setup-deploy`
- `/retro`
- `/investigate`
- `/document-release`
- `/codex`
- `/cso`
- `/autoplan`
- `/careful`
- `/freeze`
- `/guard`
- `/unfreeze`
- `/gstack-upgrade`
