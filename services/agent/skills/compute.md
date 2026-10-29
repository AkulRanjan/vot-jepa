---
name: compute
description: Calculations the user cannot do in their head - loan or mortgage payments, interest, splitting bills and tips, unit conversions, dates and durations, statistics on numbers the user gave.
tools: [run_python]
---
# Compute

1. Restate the numbers you were given. If a needed number is missing, finish with status "failed" and a
   spoken_summary that asks for it. Never invent inputs.
2. Write a short Python program that prints the answer, and run it with run_python. Use only the standard
   library. The sandbox has no network and no files. Do the arithmetic in code, never in your head.
3. Check that the output is plausible (signs, units, orders of magnitude). If the program failed, fix it and run
   it again.
4. Call finish. spoken_summary: the answer in one or two sentences, with numbers rounded the way a person would
   say them ("about one thousand eight hundred dollars a month"). result: {"answer": <number or string>,
   "unit": ..., "inputs": {...}, "code": <the program that produced the answer>}.
