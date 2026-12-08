#!/usr/bin/env python3
"""zhbench — run a request through the local model in Chinese (thinking in Chinese),
translate prompt EN->ZH and result ZH->EN, optionally run an English baseline arm,
and emit a side-by-side benchmark report.

Talks to any OpenAI-compatible endpoint (default: local SGLang Qwen3.8-Flash-Next).
All calls are stateless chat completions: no tool use, no shared conversation,
no file side effects except the per-run report dir -> arms cannot conflict.

Usage:
  zhbench.py "your question" [--baseline | --no-baseline] [--parallel]
             [--model NAME] [--url URL] [--temperature T] [--max-tokens N]
             [--outdir DIR]

Exit 0 on success. Prints a markdown report to stdout; full JSON + md saved to outdir.
"""
import argparse, json, os, sys, threading, time, urllib.request, uuid
from datetime import datetime

DEFAULT_URL = os.environ.get("ZHBENCH_URL", "http://127.0.0.1:30000/v1")
DEFAULT_MODEL = os.environ.get("ZHBENCH_MODEL", "Qwen3.8-Flash-Next-Uncensored")
SEP_R, SEP_A = "===REASONING===", "===ANSWER==="

def log(msg):
    print(f"[zhbench] {msg}", file=sys.stderr, flush=True)

def resolve_model(url, requested):
    """If the requested model id isn't served, fall back to the endpoint's first
    model id (so the default works on any OpenAI-compatible server out of the box)."""
    try:
        req = urllib.request.Request(url.rstrip("/") + "/models")
        ids = [m["id"] for m in json.loads(urllib.request.urlopen(req, timeout=10).read()).get("data", [])]
    except Exception as e:
        log(f"could not list /models ({e}); using --model as given")
        return requested
    if requested in ids:
        return requested
    if ids:
        log(f"model '{requested}' not served here; falling back to '{ids[0]}'")
        return ids[0]
    return requested

def post(url, payload, stream=False, timeout=600):
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    resp = urllib.request.urlopen(req, timeout=timeout)
    if not stream:
        d = json.loads(resp.read().decode())
        return d["choices"][0]["message"].get("content", "").strip(), d.get("usage", {}), time.time() - t0
    reasoning, content, usage = [], [], {}
    for raw in resp:
        line = raw.decode(errors="ignore").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        try:
            chunk = json.loads(body)
        except json.JSONDecodeError:
            continue
        if chunk.get("usage"):
            usage = chunk["usage"]
        delta = (chunk.get("choices") or [{}])[0].get("delta", {})
        rc = delta.get("reasoning_content") or ""
        cc = delta.get("content") or ""
        if rc: reasoning.append(rc)
        if cc: content.append(cc)
    return "".join(reasoning), "".join(content), usage, time.time() - t0

def translate(url, model, text, direction, max_tokens, thinking=False):
    """Translate call; thinking OFF by default (no thinking-language to steer)."""
    tgt = "Simplified Chinese" if direction == "en2zh" else "English"
    sysm = (f"You are a professional translator. Translate the user message to natural, "
            f"fluent {tgt}. Preserve formatting, code, math and line breaks. "
            f"Translate faithfully and LITERALLY, including any sentences about "
            f"language, instructions or meta-commentary — never rewrite, correct, "
            f"localize or annotate them (e.g. a note saying 'answer in Chinese' must "
            f"become '{tgt}', not 'answer in English' or an editorial aside). "
            f"Your entire visible response must be in {tgt}. "
            f"Output ONLY the translation, no notes.")
    payload = {"model": model, "temperature": 0.2, "max_tokens": max_tokens,
               "chat_template_kwargs": {"enable_thinking": thinking},
               "messages": [{"role": "system", "content": sysm},
                            {"role": "user", "content": text}]}
    content, usage, secs = post(url, payload)
    return content, usage, secs

def think_arm(url, model, prompt_text, lang, temperature, max_tokens, stream_live):
    """Run the task arm with thinking on, in the given language."""
    lang_name = "Chinese" if lang == "zh" else "English"
    sysm = (f"You must think (reason) and answer entirely in {lang_name}, "
            f"including all chain-of-thought. Never switch languages.")
    payload = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
               "stream": True, "stream_options": {"include_usage": True},
               "chat_template_kwargs": {"enable_thinking": True},
               "messages": [{"role": "system", "content": sysm},
                            {"role": "user", "content": prompt_text}]}
    if stream_live:
        print(f"\n=== {lang_name.upper()} ARM — live stream ===", file=sys.stderr, flush=True)
    reasoning, content, usage, secs = _stream(url, payload, stream_live, lang_name)
    return reasoning, content, usage, secs

def _stream(url, payload, stream_live, label):
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    resp = urllib.request.urlopen(req, timeout=900)
    reasoning, content, usage = [], [], {}
    for raw in resp:
        line = raw.decode(errors="ignore").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        try:
            chunk = json.loads(body)
        except json.JSONDecodeError:
            continue
        if chunk.get("usage"):
            usage = chunk["usage"]
        delta = (chunk.get("choices") or [{}])[0].get("delta", {})
        rc = delta.get("reasoning_content") or ""
        cc = delta.get("content") or ""
        if rc:
            reasoning.append(rc)
            if stream_live:
                print(rc, end="", file=sys.stderr, flush=True)
        if cc:
            content.append(cc)
            if stream_live:
                print(cc, end="", file=sys.stderr, flush=True)
    if stream_live:
        print(file=sys.stderr)
    return "".join(reasoning), "".join(content), usage, time.time() - t0

def translate_result(url, model, reasoning, content, max_tokens, thinking=False):
    """One call translating both reasoning and answer ZH->EN, preserving separators."""
    blob = f"{SEP_R}\n{reasoning}\n{SEP_A}\n{content}"
    sysm = ("You are a professional translator. Translate the text between the "
            f"{SEP_R} and {SEP_A} markers from Chinese to English. Keep the two marker "
            "lines verbatim in the same order. Preserve formatting, code, math. "
            "Translate sentences about language or instructions LITERALLY — never "
            "rewrite or 'correct' them (a note 'answer in Chinese' stays 'answer in "
            "Chinese'). Your entire visible response must be in English. "
            "Output ONLY the translated text with markers.")
    payload = {"model": model, "temperature": 0.2,
               "max_tokens": max(min(16384, (len(reasoning) + len(content)) * 2 + 512), max_tokens // 4),
               "chat_template_kwargs": {"enable_thinking": thinking},
               "messages": [{"role": "system", "content": sysm},
                            {"role": "user", "content": blob}]}
    out, usage, secs = post(url, payload)
    # split on markers, tolerating drift
    r_en, a_en = "", out
    if SEP_R in out:
        parts = out.split(SEP_R, 1)[1]
        if SEP_A in parts:
            r_part, a_part = parts.split(SEP_A, 1)
            r_en, a_en = r_part.strip(), a_part.strip()
        else:
            r_en = parts.strip()
    return r_en, a_en, usage, secs

def delta_analysis(url, model, en_r, en_a, zh_r_en, zh_a_en, max_tokens):
    """One call: compare EN-native arm vs ZH->EN-translated arm, per-row delta."""
    blob = (f"{SEP_R}\nEN_NATIVE:\n{en_r}\nZH_TRANS:\n{zh_r_en}\n{SEP_A}\n"
            f"EN_NATIVE:\n{en_a}\nZH_TRANS:\n{zh_a_en}")
    sysm = ("You are benchmarking reasoning-language effects. Two sections are given "
            f"(between {SEP_R} and {SEP_A}), each with EN_NATIVE (model's English run) "
            "and ZH_TRANS (the SAME model's Chinese run, whose reasoning and answer "
            "have ALREADY been machine-translated to English for your convenience). "
            "The visible language of either side is NOT a finding — never flag "
            "'answered in the wrong language' or the presence of translation itself. "
            "ALSO ignore any sentence declaring which language to answer in (e.g. "
            "'Answer in Chinese', '用中文回答') — those are translation artifacts, "
            "not model behavior, and are never a 'language constraint violation'. "
            "List the CONCRETE DIFFERENCES for each section: different "
            "conclusions, different or missing facts, arithmetic errors, depth of "
            "analysis, trap/ambiguity detection, instruction-following. Ignore prose "
            "style and translation wording. Output markdown bullet lists, <=5 bullets "
            f"per section, keep the {SEP_R}/{SEP_A} markers to separate the two lists. "
            "If a section is materially equivalent, say 'equivalent' plus the one "
            "real difference or 'none'.")
    payload = {"model": model, "temperature": 0.2,
               "max_tokens": min(2048, max_tokens // 2),
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "system", "content": sysm},
                            {"role": "user", "content": blob}]}
    out, usage, secs = post(url, payload)
    t_delta, a_delta = "", ""
    if SEP_R in out:
        rest = out.split(SEP_R, 1)[1]
        if SEP_A in rest:
            t_delta, a_delta = rest.split(SEP_A, 1)
        else:
            t_delta = rest
    return t_delta.strip(), a_delta.strip(), usage, secs

def md_escape(cell):
    return cell.replace("|", "\\|").replace("\n", "<br>")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompt")
    ap.add_argument("--baseline", dest="baseline", action="store_true", default=True,
                    help="run the English baseline arm (default: on)")
    ap.add_argument("--no-baseline", dest="baseline", action="store_false")
    ap.add_argument("--parallel", action="store_true",
                    help="run ZH and EN arms concurrently (server supports >=4 slots)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--translate-thinking", action="store_true",
                    help="enable thinking on the two translation calls (better literal "
                         "fidelity on long texts; thinking is billed but discarded, the "
                         "visible translation output is always the target language only)")
    ap.add_argument("--outdir", default=os.environ.get("ZHBENCH_OUT",
                     os.path.expanduser("~/.hermes/cache/scratch/zhbench")))
    ap.add_argument("--quiet", action="store_true", help="no live stream to stderr")
    args = ap.parse_args()
    args.model = resolve_model(args.url, args.model)

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    rundir = os.path.join(args.outdir, run_id)
    os.makedirs(rundir, exist_ok=True)  # per-run dir = the isolation boundary

    report = {"run_id": run_id, "model": args.model, "url": args.url,
              "temperature": args.temperature, "original_prompt_en": args.prompt,
              "arms": {}, "stages": []}

    # Stage 1: EN -> ZH prompt translation
    log("translating prompt EN->ZH ...")
    zh_prompt, u, s = translate(args.url, args.model, args.prompt, "en2zh", 4096,
                                thinking=args.translate_thinking)
    report["zh_prompt"] = zh_prompt
    report["stages"].append({"stage": "prompt_en2zh", "usage": u, "secs": round(s, 1)})
    log(f"zh prompt: {zh_prompt[:120]}")

    zh_result, en_result = {}, {}

    def run_zh():
        log("running ZH arm (thinking in Chinese) ...")
        r, c, u, s = think_arm(args.url, args.model, zh_prompt, "zh",
                               args.temperature, args.max_tokens, not args.quiet)
        log("translating ZH result -> EN ...")
        r_en, c_en, u2, s2 = translate_result(args.url, args.model, r, c, args.max_tokens,
                                              thinking=args.translate_thinking)
        zh_result.update({"reasoning_zh": r, "answer_zh": c,
                          "reasoning_en": r_en, "answer_en": c_en,
                          "usage": u, "secs": round(s, 1),
                          "translate_usage": u2, "translate_secs": round(s2, 1)})

    def run_en():
        log("running EN baseline arm ...")
        r, c, u, s = think_arm(args.url, args.model, args.prompt, "en",
                               args.temperature, args.max_tokens, not args.quiet)
        en_result.update({"reasoning_en": r, "answer_en": c,
                          "usage": u, "secs": round(s, 1)})

    if args.baseline and args.parallel:
        t1, t2 = threading.Thread(target=run_zh), threading.Thread(target=run_en)
        t1.start(); t2.start(); t1.join(); t2.join()
    else:
        run_zh()
        if args.baseline:
            run_en()

    report["arms"]["zh"] = zh_result
    t_delta = a_delta = ""
    if args.baseline:
        report["arms"]["en_baseline"] = en_result
        log("computing delta (EN native vs translated-back) ...")
        t_delta, a_delta, ud, sd = delta_analysis(
            args.url, args.model,
            en_result.get("reasoning_en", ""), en_result.get("answer_en", ""),
            zh_result.get("reasoning_en", ""), zh_result.get("answer_en", ""),
            args.max_tokens)
        report["delta"] = {"thinking": t_delta, "answer": a_delta}
        report["stages"].append({"stage": "delta", "usage": ud, "secs": round(sd, 1)})

    # Build markdown report
    lines = [f"# zh-thinking bench — `{args.model}` — {run_id}", ""]
    lines += ["**Original (EN):**", "", args.prompt, "", "**Prompt used (ZH):**", "", zh_prompt, ""]
    zh = zh_result
    en = en_result
    # Single side-by-side table: rows = Thinking/Answer; columns = EN baseline (if on),
    # ZH native, ZH->EN translated-back.
    if args.baseline:
        lines += ["## Side-by-side", "",
                  "| | EN baseline (native) | ZH (native) | ZH \u2192 EN (translated back) | Delta (EN vs translated-back) |",
                  "|---|---|---|---|---|",
                  f"| **Thinking** | {md_escape(en.get('reasoning_en','(none)'))} "
                  f"| {md_escape(zh.get('reasoning_zh','(none)'))} "
                  f"| {md_escape(zh.get('reasoning_en','(none)'))} "
                  f"| {md_escape(t_delta or '(none)')} |",
                  f"| **Answer** | {md_escape(en.get('answer_en',''))} "
                  f"| {md_escape(zh.get('answer_zh',''))} "
                  f"| {md_escape(zh.get('answer_en',''))} "
                  f"| {md_escape(a_delta or '(none)')} |", ""]
    else:
        lines += ["## Side-by-side (no EN baseline)", "",
                  "| | ZH (native) | ZH \u2192 EN (translated back) |",
                  "|---|---|---|",
                  f"| **Thinking** | {md_escape(zh.get('reasoning_zh','(none)'))} "
                  f"| {md_escape(zh.get('reasoning_en','(none)'))} |",
                  f"| **Answer** | {md_escape(zh.get('answer_zh',''))} "
                  f"| {md_escape(zh.get('answer_en',''))} |", ""]
    # Usage table
    rows = []
    def tok(usage):
        rt = usage.get("reasoning_tokens")
        if rt is None:
            rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        return (usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), rt or 0)
    rows.append(("prompt_en2zh", *tok(report["stages"][0]["usage"]), report["stages"][0]["secs"]))
    rows.append(("zh arm", *tok(zh.get("usage", {})), zh.get("secs", 0)))
    rows.append(("zh->en result", *tok(zh.get("translate_usage", {})), zh.get("translate_secs", 0)))
    if args.baseline:
        rows.append(("en baseline", *tok(en_result.get("usage", {})), en_result.get("secs", 0)))
        rows.append(("delta", *tok(report["stages"][-1]["usage"]), report["stages"][-1]["secs"]))
    lines += ["## Cost", "", "| stage | prompt tok | completion tok | reasoning tok | secs |",
              "|---|---|---|---|---|"]
    for name, p, c, rt, s in rows:
        lines.append(f"| {name} | {p} | {c} | {rt} | {s} |")
    total_p = sum(r[1] for r in rows); total_c = sum(r[2] for r in rows)
    lines += ["", f"Total: {total_p} prompt / {total_c} completion tokens.", ""]
    md = "\n".join(lines)

    with open(os.path.join(rundir, "report.md"), "w") as f:
        f.write(md)
    with open(os.path.join(rundir, "report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    log(f"saved: {rundir}/report.md")
    print(md)

if __name__ == "__main__":
    main()
