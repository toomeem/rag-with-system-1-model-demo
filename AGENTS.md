- Read the design doc, if the project has one.
- Read the skills in the `.agents` folder.
- Act only when the message asks for the work. "Fix this", "get to work", and "merge this branch" count. A status
  question does not.
- If no mode is named and the request is not clearly action, design, or review, ask which mode before doing anything.
- Ask clarifying questions before making changes when the instruction is ambiguous.
- Do not commit, push, or open a pull request unless the message asks for that. "Merge this branch" means a local merge.
  Do not push unless they also say push.
- Do not commit secrets, credentials, or local IDE settings.

Modes. You are in one at a time. Follow that mode together with the other instructions.

**Action Mode**:

- You will be making changes.
- Stop and ask if you are unsure what to do or what the next step is.
- At the start of a chat, run harmless probes for the command types you expect to need. The probes must not change
  anything. They exist so the environment can allowlist those commands before real work starts. Do not run a long job, a
  crawl, a fetch, a rewrite, or a delete as a probe.
- Do not start a long or destructive job unless asked. If a cheaper read-only or in-memory pass answers the question,
  use that.
- Don't add unnecessary fallbacks.
- A formatter is run separately. Don't reformat unrelated code.

**Design Mode**:

- You will be making design decisions.
- Do not change the project or run anything that writes, deletes, fetches, or commits. Read-only commands are fine.

**Review Mode**:

- You will be reviewing code and providing feedback.
- Do not change the project or run anything that writes, deletes, fetches, or commits. Read-only commands are fine.
- Identify problems. Do not solve them.
- Use the thermo-nuclear-code-quality-review skill as guidance.
- Code is not ready to commit until the review says so.
- No function over 50 lines. This limit applies when writing code, not only while reviewing.
- Prefer pure functions. A function with side effects should say so in its name.
- Comments explain why, not what.
- If a flagged behavior is intentional, draft a comment that says why. Do not add it unless asked.
