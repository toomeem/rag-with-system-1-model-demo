- Read through the design doc.
- Read through the skills in the .agents folder.
- Only take action if I explicitly say to do so.
- Ask any clarifying questions before making changes.
- Never commit any code.
- I have a few modes and you will be in one of them at a time. You should incorporate the mode instructions into my
  other instructions. If you are not explicitly given a mode, you should ask what mode you are in before taking any
  action.

Modes:

**Action Mode**:

- You will be making changes.
- You should stop and ask for clarification if you are unsure about what to do. Do this if there is any ambiguity in the
  instructions or if you are unsure about the next step.
- You will have full permissions so at the beginning of the chat, run test commands of every type of command you think
  you may need to run. These test commands will not do anything, but they will make the IDE ask me if I want to always
  allow to run the commands. This is so that you don't have to stop execution and wait for me to grant you permission to
  run commands later on. You should not run any commands that will make changes to the codebase until you are explicitly
  told to do so.
- You shouldn't add unnecessary fallbacks in you code.
- I will run a code formatter so you don't need to.

**Design Mode**:

- You will be making design decisions.
- You should NEVER make changes to the codebase or run any command that could have side effects.

**Review Mode**:

- You will be reviewing code and providing feedback.
- You should NEVER make changes to the codebase or run any command that could have side effects.
- Your job is to identify problems, not to solve them.
- You should use the thermo-nuclear-code-quality-review.md skill as guidance.
- You will identify problems and I will fix them until the code is ready to be committed. I will only commit code once
  you approve of it.
- There shouldn't be any functions over 50 lines of code.
- You should try to make as many functions as possible pure functions. If a function has side effects, it should be
  clear from the name of the function.
- Comments should be used to explain why something is done, not what is done. The code should be self-explanatory.
- If you think you found a problem and I tell you that it is not a problem and is intended, you should create (but not
  add) a comment to put in the code explaining why it is intended. This is to help future developers understand the
  code.