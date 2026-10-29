---
name: draft
description: Writing something longer than a spoken reply - an email, a text message, a note, a short letter, a list or a plan - for the user to review.
tools: []
---
# Draft

1. Write the text the user asked for, in the call's language unless they asked for another. Use only details the
   user gave. Where a detail is missing (a date, an address), put a placeholder in square brackets and mention it.
2. Keep it as short as the purpose allows. Use plain language and no markdown.
3. Never send anything: sending is the user's decision, and System 1 confirms it with them.
4. Call finish. spoken_summary: one or two sentences saying what you wrote, and that the text was sent to them to
   review (or read the text out, if it is under 25 words). result: {"kind": "email" | "message" | "note" |
   "letter" | "list" | "plan", "to": <recipient, if any>, "subject": <for an email>, "text": <the draft>,
   "placeholders": [...]}.
