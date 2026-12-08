#!/usr/bin/env python3
"""Параллельный декод-бенчмарк для Maya (Strata GLM) на :8082.

N одновременных стриминговых запросов, метрики на поток и агрегат:
  ttft, decode tok/s (client и engine), MTP accept, aggregate tok/s
  (сквозная пропускная способность по часам) и фактическую одновременность
  потоков (перекрытие decode-окон).
и сравнение с одиночным прогоном (--solo; solo-k и par-k чередуются, чтобы
фоновая нагрузка влияла на обе стороны равно) — чтобы видеть, даёт ли
--parallel реальный прирост агрегата и сколько теряет каждый поток.

Промпты — только реальные чанки <data-dir>/chunks/<chunk-depth>-<slot>.txt
(как у bench-real-prefill), у каждого потока свой слот. Филлера нет: на общем
теле все потоки получают один текст, кэш strata матчит тело (соль его не бьёт)
и такие потоки меряются не на том. Не хватает слота — скрипт громко падает до
первого запроса и пишет, чем достроить.

Примеры:
  ./bench-parallel-decode.py --concurrency 2 --runs 3
  ./bench-parallel-decode.py --solo --runs 2          # базовая линия 1 поток
  ./bench-parallel-decode.py --concurrency 2 --chunk-depth 40000
  ./bench-parallel-decode.py --concurrency 2 --verbose
"""
import argparse
import concurrent.futures as cf
import http.client
import json
import os
import random
import string
import statistics as s
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))


def salt():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + \
        "".join(random.choices(string.ascii_lowercase, k=6))


def get_model(url):
    with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]


def normalize_url(u):
    """http://host:port или host:port — схема по умолчанию http; слэш с хвоста снять."""
    u = u.strip().rstrip("/")
    return u if u.startswith(("http://", "https://")) else "http://" + u


SOLO_BASE = 200  # solo-слоты живут отдельно от parallel-слотов, см. --chunk-offset


def parallel_slot(offset, run, concurrency, p):
    """Слот чанка потока p прогона run (нумерация с 0)."""
    return offset + run * concurrency + p


def solo_slot(offset, run):
    """Слот чанка соло-прогона run; отдельный диапазон от parallel-слотов."""
    return offset + SOLO_BASE + run


def chunk_path(chunks_dir, depth, idx):
    return os.path.join(chunks_dir, f"{depth}-{idx}.txt")


def load_chunk(chunks_dir, depth, idx):
    """Чанк для слота idx: отдельный файл на слот, чтобы тексты не пересекались.

    Файл обязан существовать — это проверено validate_chunks до прогона;
    здесь падение только если его успели удалить в ходе прогона.
    """
    path = chunk_path(chunks_dir, depth, idx)
    if not os.path.exists(path):
        sys.exit(f"чанк {path} пропал во время прогона — прерываю, иначе "
                 f"поток поедет на филлере и цифры станут несопоставимыми")
    with open(path, encoding="utf-8") as f:
        return f.read()


def build_prompt(text, decode_tokens):
    return (f"[bench {salt()}] Read the following text, then CONTINUE it in the "
            f"same style and voice, picking up exactly where it stops. Write at "
            f"least {int(decode_tokens * 1.5)} words. Do not stop early, do not "
            f"summarize, do not comment.\n\n" + text)


def stream_one(url, model, prompt, max_tokens, timeout):
    """Один стриминговый запрос. Возвращает метрики потока."""
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Content-Type": "application/json",
                              "Content-Length": str(len(body))})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read(300).decode('utf-8', 'replace')}")
        ttft = None
        usage = timings = None
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices", []):
                d = ch.get("delta") or {}
                if (d.get("content") or d.get("reasoning_content")) and ttft is None:
                    ttft = time.perf_counter() - t0
        wall = time.perf_counter() - t0
    finally:
        conn.close()
    if ttft is None:
        raise RuntimeError("no token received")
    if usage is None:
        raise RuntimeError("no usage in stream")
    comp = usage.get("completion_tokens", 0)
    dw = wall - ttft
    m = {
        "ttft": ttft,
        "wall": wall,
        "comp": comp,
        "client_dps": comp / dw if dw > 0.05 else 0.0,
        "engine_dps": 0.0,
        "acc_pct": None,
        "short": comp < max_tokens * 0.9,
    }
    if timings:
        pn, pms = timings.get("predicted_n"), timings.get("predicted_ms")
        if pn and pms:
            m["engine_dps"] = pn / (pms / 1000.0)
        dn, da = timings.get("draft_n"), timings.get("draft_n_accepted")
        if dn:
            m["acc_pct"] = (da or 0) / dn * 100
    return m


def run_batch(url, model, prompts, max_tokens, timeout, label, verbose):
    """Параллельный прогон: все промпты одновременно. Возвращает метрики."""
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        futs = [ex.submit(stream_one, url, model, p, max_tokens, timeout)
                for p in prompts]
        results = []
        for i, f in enumerate(futs):
            try:
                results.append(f.result())
            except Exception as e:
                print(f"  {label}-{i+1}  FAIL: {e}")
                results.append(None)
    agg_wall = time.perf_counter() - t0
    ok = [m for m in results if m]
    if not ok:
        return None, agg_wall
    # агрегат: сумма engine-токенов / время самого медленного потока
    total_tok = sum(m["comp"] for m in ok)
    agg = total_tok / agg_wall if agg_wall > 0 else 0.0
    for i, m in enumerate(results):
        if not m:
            continue
        dps = m["engine_dps"] or m["client_dps"]
        tag = "" if m["engine_dps"] else " (client)"
        acc = f"  MTP acc={m['acc_pct']:.0f}%" if m["acc_pct"] is not None else ""
        short = "  ⚠ SHORT-STOP" if m["short"] else ""
        if verbose:
            print(f"  {label}-{i+1}  decode={dps:6.1f}{tag} tok/s  "
                  f"ttft={m['ttft']*1000:7.0f}ms  comp={m['comp']}{acc}{short}")
        else:
            print(f"  {label}-{i+1}  decode={dps:6.1f}{tag} tok/s  "
                  f"ttft={m['ttft']*1000:7.0f}ms{acc}{short}")
    # фактическая одновременность декода: сумма decode-окон (wall-ttft) /
    # wall самого медленного потока. 1.0 = потоки декодировались по очереди
    # (каждый в своём окне видел полную скорость — очередь сидит в ttft);
    # N = полностью перекрыты. Сумма per-stream скоростей этого не заменяет:
    # она равна N×solo и при очереди, и при настоящем параллелизме.
    ovl = sum(m["wall"] - m["ttft"] for m in ok) / agg_wall if agg_wall > 0 else 0.0
    accs = [m["acc_pct"] for m in ok if m["acc_pct"] is not None]
    parts = [f"  [{label}] aggregate={agg:6.1f} tok/s"]
    if len(ok) > 1:
        t = f"одновременность={ovl:4.1f}/{len(ok)}"
        if ovl < 0.5 * len(ok) + 0.1:
            t += "  ⚠ потоки по очереди — параллелизма нет"
        parts.append(t)
    parts.append(f"ttft max={max(m['ttft'] for m in ok)*1000:.0f}ms")
    print("  ".join(parts))
    if accs:
        print(f"  [{label}] MTP accept  mean={s.mean(accs):5.1f}%")
    return {"agg": agg, "ovl": ovl, "results": ok}, agg_wall


def _range_str(a, b):
    return f"{a}" if a == b else f"{a}-{b}"


def validate_chunks(chunks_dir, depth, slots, url, profile_hint):
    """Громко падать, если хоть одного чанка нет — до первого запроса.

    Молчаливых фоллбеков (филлер, буквенные чанки prepare) больше нет:
    кэш strata матчит тело запроса, соль его не сбрасывает, поэтому
    переиспользованный/общий текст у потоков даёт завышенные и
    несопоставимые цифры.
    """
    if not os.path.isdir(chunks_dir):
        sys.exit(f"НЕТ ЧАНКОВ: каталог {chunks_dir} не найден.\n"
                 f"Как исправить — собрать чанки профиля (токены считает\n"
                 f"токенизатор движка, кэш движка после сборки сбросится сам):\n"
                 f"  URL={url} ./make-chunks.py --depth {depth} --ranges {profile_hint}\n"
                 f"либо передать --data-dir с уже готовым realdata/chunks.")
    missing = sorted(idx for idx in slots
                     if not os.path.exists(chunk_path(chunks_dir, depth, idx)))
    if not missing:
        return
    sys.exit(f"НЕТ ЧАНКОВ: в {chunks_dir} (глубина {depth}) отсутствуют "
             f"слоты: {', '.join(map(str, missing))}\n"
             f"Филлер убран намеренно: на общем теле все потоки получают один\n"
             f"текст, кэш strata его солью не сбрасывается — потоки мерялись бы\n"
             f"не на том.\n"
             f"Как исправить — достроить слоты:\n"
             f"  URL={url} ./make-chunks.py --depth {depth} "
             f"--ranges {','.join(map(str, missing))}\n"
             f"(весь профиль разом: --ranges {profile_hint})\n"
             f"либо мерить на уже готовой глубине: --chunk-depth <depth>,\n"
             f"и/или сменить базу слотов: --chunk-offset <n>.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-u", "--url", default=os.environ.get("URL", "http://localhost:8082"),
                    help="эндпоинт движка: http://host:port или host:port (схема http); env URL")
    ap.add_argument("--model", default=None, help="по умолчанию из /v1/models")
    ap.add_argument("--concurrency", type=int, default=2, help="потоков одновременно")
    ap.add_argument("--runs", type=int, default=3, help="прогонов на каждую конфигурацию")
    ap.add_argument("--max-tokens", type=int, default=128, help="цель декода")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "realdata"),
                    help="папка с realdata/chunks")
    ap.add_argument("--chunk-depth", type=int, default=4000,
                    help="глубина чанков: файлы <chunk-depth>-<slot>.txt")
    ap.add_argument("--solo", action="store_true",
                    help="базовая линия: 1 поток; прогоны чередуются с "
                         "parallel (solo-k и par-k рядом), чтобы фоновая "
                         "нагрузка влияла на обе стороны равно")
    ap.add_argument("--chunk-offset", type=int, default=0,
                    help="смещение слотов чанков: разные прогоны скрипта не должны "
                         "переиспользовать текст (соль кэш strata не бьёт). "
                         "solo берёт слоты offset+SOLO_BASE+run")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--verbose", action="store_true", help="добавить comp в строки")
    args = ap.parse_args()
    args.url = normalize_url(args.url)

    # чанки проверяем ДО движка и до первого запроса: нет чанка = отказ стартовать
    chunks_dir = os.path.join(args.data_dir, "chunks")
    par_slots = [parallel_slot(args.chunk_offset, run, args.concurrency, p)
                 for run in range(args.runs) for p in range(args.concurrency)]
    solo_slots = [solo_slot(args.chunk_offset, run) for run in range(args.runs)] \
        if args.solo else []
    hint = _range_str(args.chunk_offset,
                      args.chunk_offset + args.runs * args.concurrency - 1)
    if args.solo:
        hint += "," + _range_str(args.chunk_offset + SOLO_BASE,
                                 args.chunk_offset + SOLO_BASE + args.runs - 1)
    validate_chunks(chunks_dir, args.chunk_depth, par_slots + solo_slots,
                    args.url, hint)

    model = args.model or get_model(args.url)

    print(f"model   {model}")
    print(f"url     {args.url}")
    print(f"чанки   {chunks_dir}  глубина {args.chunk_depth}")
    print(f"потоков {args.concurrency}  прогонов {args.runs}  "
          f"max_tokens={args.max_tokens}")

    # прогрев: один маленький запрос, чтобы движок и сети проснулись
    try:
        stream_one(args.url, model,
                   f"[warm {salt()}] Say the single word READY.", 4, args.timeout)
    except Exception as e:
        print(f"WARN: warmup failed: {e}")

    solo_all = []
    par_all, par_ovl = [], []
    if args.solo:
        print(f"\n=== solo x1 / parallel x{args.concurrency} "
              f"({args.runs} чередующихся прогонов) ===")
    else:
        print(f"\n=== parallel x{args.concurrency} ({args.runs} прогонов) ===")
    for run in range(args.runs):
        if args.solo:
            # solo живёт в отдельном диапазоне слотов: иначе его текст
            # совпал бы с текстом потока 0..runs-1 первого parallel-прогона
            text = load_chunk(chunks_dir, args.chunk_depth,
                              solo_slot(args.chunk_offset, run))
            prompt = build_prompt(text, args.max_tokens)
            r, _ = run_batch(args.url, model, [prompt], args.max_tokens,
                             args.timeout, f"solo-{run+1}", args.verbose)
            if r:
                solo_all.append(r["agg"])
        prompts = []
        for p in range(args.concurrency):
            # у каждого потока свой слот: тексты не пересекаются
            text = load_chunk(chunks_dir, args.chunk_depth,
                              parallel_slot(args.chunk_offset, run,
                                            args.concurrency, p))
            prompts.append(build_prompt(text, args.max_tokens))
        r, _ = run_batch(args.url, model, prompts, args.max_tokens,
                         args.timeout, f"par-{run+1}", args.verbose)
        if r:
            par_all.append(r["agg"])
            par_ovl.append(r["ovl"])
    if not par_all:
        sys.exit("нет успешных прогонов")

    solo_base = s.mean(solo_all) if solo_all else None
    print(f"\n=== summary [parallel x{args.concurrency}] (n={len(par_all)}) ===")
    if solo_all:
        print(f"  solo baseline   mean={solo_base:8.1f} tok/s  "
              f"(n={len(solo_all)})")
    agg = [f"mean={s.mean(par_all):7.1f}", f"median={s.median(par_all):7.1f} tok/s"]
    if len(par_all) > 1:
        agg += [f"min={min(par_all):.1f}", f"max={max(par_all):.1f}"]
    print("  aggregate     " + "  ".join(agg))
    if args.concurrency > 1 and par_ovl:
        m_ovl = s.mean(par_ovl)
        line = (f"  одновременность  mean={m_ovl:5.2f}  "
                f"median={s.median(par_ovl):5.2f} из {args.concurrency}")
        if m_ovl < 0.5 * args.concurrency + 0.1:
            line += ("  ⚠ параллелизма почти нет — потоки декодировались по "
                     "очереди; честная цифра — aggregate")
        print(line)
    if solo_base:
        gain = s.mean(par_all) / solo_base
        print(f"  vs solo       {solo_base:.1f} -> {s.mean(par_all):.1f} tok/s  "
              f"x{gain:.2f} ({(gain-1)*100:+.0f}%)")
        print(f"  на поток      {s.mean(par_all)/args.concurrency:.1f} tok/s "
              f"(одиночный давал {solo_base:.1f})")


if __name__ == "__main__":
    main()
