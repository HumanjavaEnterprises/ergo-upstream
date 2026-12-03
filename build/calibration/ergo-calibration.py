#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""ergo-calibration.py — the DeepSeek-V4.1 calibration set re-rendered in Ergo's chat format.

  python3 -I ergo-calibration.py DS41_calibration.txt OUT.txt [ERGO_tokenizer.json]

Source: deepseek-v41-upstream/build/calibration (md5 e89e9a932b225f4f38cb57c9ef1fcef0; sources and licenses in its
SOURCES.md). Same chunks, same order; only the role markup changes to Ergo's template:
  <｜System｜>X                          -> System<ctrl0>X<ctrl100>
  <｜User｜>[tool output]\\nX             -> CodeExecutor<ctrl0>X<ctrl100>
  <｜User｜>X                            -> User<ctrl0>X<ctrl100>
  <｜Assistant｜></think>Y<｜end▁of▁sentence｜> -> Assistant<ctrl0><ctrl1><ctrl2>Y<ctrl100>  (empty reasoning block)
Turns are joined by a newline, as the template does. Run llama-imatrix with --parse-special so <ctrlN> become the
real control tokens. Deterministic; prints md5 and, with a tokenizer, the token count.
"""
import hashlib, re, sys

SRC_MD5 = "e89e9a932b225f4f38cb57c9ef1fcef0"
src, out = sys.argv[1:3]
raw = open(src, "rb").read()
if hashlib.md5(raw).hexdigest() != SRC_MD5:
    sys.exit(f"{src}: md5 != {SRC_MD5} (not the pinned DS41 calibration set)")
ROLE = re.compile(r"(<｜System｜>|<｜User｜>|<｜Assistant｜>)")
EOS = "<｜end▁of▁sentence｜>"


text = raw.decode("utf-8")
res = ROLE.sub(lambda m: "\x00" + m.group(1), text)
segs = res.split("\x00")
# Windows cut from long trajectories can start mid-turn, so a stray EOS (turn end) can sit outside an assistant
# segment: it becomes <ctrl100>, Ergo's turn end.
fix = lambda t: t.replace(EOS, "<ctrl100>")
outp = [fix(segs[0])]
for seg in segs[1:]:
    m = ROLE.match(seg)
    if outp[-1] and not outp[-1].endswith("\n"):
        outp.append("\n")  # a window that starts mid-turn: the next turn still begins on its own line
    role, body = m.group(1), seg[m.end():]
    # a turn ends at EOS (assistant) or at the chunk separator before the next non-chat chunk; keep trailing text
    if role == "<｜Assistant｜>":
        body = body[len("</think>"):] if body.startswith("</think>") else body
        if EOS in body:
            y, rest = body.split(EOS, 1)
        else:
            y, rest = body, ""
        # DS41 concatenates turns with no separator; Ergo joins them with "\n". rest is "" (next turn follows) or the
        # blank-line chunk separator plus any plain-text chunks before the next marker.
        outp.append("Assistant<ctrl0><ctrl1><ctrl2>" + y + "<ctrl100>" + (fix(rest) or "\n"))
    else:
        label = "System" if role == "<｜System｜>" else "User"
        if label == "User" and body.startswith("[tool output]"):
            label, body = "CodeExecutor", body[len("[tool output]"):].lstrip("\n")
        outp.append(label + "<ctrl0>" + fix(body) + "<ctrl100>\n")
s = "".join(outp)
assert not ROLE.search(s) and EOS not in s
open(out, "w", encoding="utf-8").write(s)
print(f"{out}: {len(s.encode())} bytes, md5 {hashlib.md5(s.encode()).hexdigest()}")
if len(sys.argv) > 3:
    from tokenizers import Tokenizer
    print("tokens", len(Tokenizer.from_file(sys.argv[3]).encode(s, add_special_tokens=False).ids))
