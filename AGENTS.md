- Read the design doc, if the project has one.
- Read a skill when the mode or the request matches it. Review mode uses the review skill.
- Act only when the message asks for the work. "Fix this", "get to work", and "merge this branch" count. A status
  question does not.
- If no mode is named and the request is not clearly action, design, or review, ask which mode before doing anything.
- Ask clarifying questions before making changes when the instruction is ambiguous.
- Do not commit, push, or open a pull request unless the message asks for that. - Do not commit secrets, credentials, or
  local IDE settings.
- Ask permission before running a command that is likely to take more than 5 minutes. If you are unsure, ask. If you are
  told to run it, do so.
- Ask permission before running a command that will cost money. If you are unsure, ask. If you are told to run it, do
  so. Provide an estimate of the cost if you can.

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
- Review the base branch compared with this branch, plus any uncommitted changes. If those disagree, say so and do not
  approve. After they commit, review the new commit.
- On a feature branch, the verdict is "ready to merge" or "not ready."
- When they describe stored data or a run, check the data and simulate the function in memory. Do not run a job that
  writes, deletes, fetches, or mutates stored state.
- A matching count is not enough. Check that the items are the ones the requirement names.
- Block on a behavior this change introduces, or on a claim this change fails. A pre-existing gap is a note.
- If they change the spec to allow a behavior, re-read the rest of it for sentences that still describe the old
  behavior.
- State the broken behavior and the condition a fix has to meet. Do not write the patch.
- Do not lead with a size limit while the behavior is wrong. Splitting only to satisfy that limit is not a fix.
- "Leave it out" means revert this branch's addition. Do not delete a file the base branch already tracks.
