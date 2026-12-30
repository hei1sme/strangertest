"""One HTML page for one result. No scripts, nothing loaded from the network."""

from html import escape

CHECKS = {
    "group_overlap": "Groups on both sides of the split",
    "duplicates": "Copies of test rows in training",
    "familiar_rows": "Test rows too close to training groups",
    "revealing_feature": "A column that gives the answer away",
    "test_labels_used": "Predictions depend on test labels",
    "test_rows_used": "Predictions depend on other test rows",
    "ignores_training": "Pipeline ignores the training data",
}
NEEDS_SPLIT = {"group_overlap", "duplicates", "familiar_rows"}
MEANING = {
    "accept": "The checks found nothing wrong, and the model meets the requirement on groups it had not seen.",
    "fix first": "Something must be repaired or explained before the score can be trusted.",
    "reject": "The model is clearly below the requirement on groups it had not seen.",
    "not enough evidence": "The data cannot settle it. More groups are needed.",
}
CSS = """
:root{--bg:#fbfaf7;--ink:#1c2126;--soft:#626a72;--line:#dcd9d1;--card:#fff;--accept:#1d7a4d;--fix:#a85b00;
--reject:#b3261e;--not:#4a5a8a}
@media(prefers-color-scheme:dark){:root{--bg:#15181b;--ink:#e9e7e2;--soft:#a2a9b0;--line:#343a40;--card:#1d2125;
--accept:#58c48d;--fix:#f0a44b;--reject:#f2857c;--not:#9fb0ea}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:860px;margin:auto;padding:32px 20px 64px}h1{font-size:40px;line-height:1.1;margin:4px 0 8px}
h2{font-size:20px;margin:36px 0 8px}p{margin:6px 0}.soft{color:var(--soft)}ul{padding-left:20px;margin:8px 0}
.verdict{border-left:8px solid var(--v);background:var(--card);padding:18px 22px}.verdict h1{color:var(--v)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--soft);font-size:14px}.n{text-align:right}.r{white-space:nowrap}.bad{color:var(--reject);font-weight:600}
.ok{color:var(--accept);font-weight:600}.wide{overflow-x:auto}svg{width:100%;height:auto;display:block}
svg text{fill:var(--ink);font:14px system-ui,sans-serif}svg .s{fill:var(--soft)}details{margin-top:12px}
"""


def _num(v, digits=3):
    return "–" if v is None or v != v else f"{v:.{digits}f}"


def _chart(r):
    rows = []
    if r.own:
        rows.append(("Own test split", r.own["auc"], None, None))
        if "auc_labels_hidden" in r.own:
            rows.append(("… test labels hidden", r.own["auc_labels_hidden"], None, None))
    rows.append(("Unseen groups", r.unseen["auc"], r.unseen["low"], r.unseen["high"]))
    rows.append(("Logistic regression, unseen", r.simple["auc"], r.simple["low"], r.simple["high"]))
    known = [v for _, *vs in rows for v in vs if v is not None and v == v] + [r.required]
    left = max(0.0, min(0.5, min(known) - 0.02))

    def x(v):
        return 230 + 460 * (v - left) / (1 - left)

    h = 40 * len(rows) + 46
    out = [f'<svg viewBox="0 0 760 {h}" role="img" aria-label="AUC on the own split and on unseen groups">']
    out.append(f'<line x1="{x(r.required):.1f}" x2="{x(r.required):.1f}" y1="8" y2="{h - 34}" stroke="var(--reject)" '
               f'stroke-dasharray="5 4"/><text x="{x(r.required):.1f}" y="{h - 14}" text-anchor="middle" class="s">'
               f"required {r.required:.2f}</text>")
    for i, (name, v, lo, hi) in enumerate(rows):
        y = 28 + 40 * i
        out.append(f'<text x="0" y="{y + 5}">{escape(name)}</text><line x1="230" x2="690" y1="{y}" y2="{y}" '
                   'stroke="var(--line)"/>')
        if lo is not None and lo == lo:
            out.append(f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y}" y2="{y}" stroke="var(--not)" '
                       'stroke-width="6" stroke-linecap="round" opacity=".45"/>')
        if v == v:
            out.append(f'<circle cx="{x(v):.1f}" cy="{y}" r="7" fill="var(--not)"/>')
        out.append(f'<text x="756" y="{y + 5}" text-anchor="end">{_num(v)}</text>')
    return "".join(out) + "</svg>"


def _alarms(a):
    share = f"about {a['real_share']:.0%} of alarms would be real" if a["real_share"] == a["real_share"] else "no alarms"
    own = f" On the own split it was {a['own_false_per_1000']:.1f}." if "own_false_per_1000" in a else ""
    limit = f" The stated limit is {a['limit']:g}." if a["limit"] is not None else " No limit was stated, so not judged."
    return (f"<p>If {a['base_rate']:.2%} of items are positive, threshold {a['threshold']:g} gives "
            f"<strong>{a['false_per_1000']:.1f} false alarms per 1,000 items</strong> on unseen groups "
            f"(95% interval {a['low']:.1f} to {a['high']:.1f}).{own}{limit}</p>"
            f"<p>It finds {a['recall']:.1%} of the positives, and {share}.</p>")


def html(r, title="Acceptance test"):
    color = {"accept": "accept", "fix first": "fix", "reject": "reject"}.get(r.verdict, "not")
    found = {f.code: f for f in r.findings}
    rows = []
    for code, name in CHECKS.items():
        if code in found:
            rows.append(f'<tr><td>{name}</td><td class="bad r">found</td><td>{escape(found[code].detail)}</td></tr>')
        elif code == "familiar_rows" and "group_overlap" in found:
            rows.append(f'<tr><td>{name}</td><td class="soft r">not checked</td><td class="soft">The same groups are on '
                        "both sides</td></tr>")
        elif code in NEEDS_SPLIT and not r.own:
            rows.append(f'<tr><td>{name}</td><td class="soft r">not checked</td><td class="soft">No split given</td></tr>')
        else:
            rows.append(f'<tr><td>{name}</td><td class="ok r">not found</td><td></td></tr>')
    body = [f'<p class="soft">{escape(title)}</p><div class="verdict" style="--v:var(--{color})">'
            f"<h1>{r.verdict.capitalize()}</h1><p>{MEANING[r.verdict]}</p><ul>"
            + "".join(f"<li>{escape(x)}</li>" for x in r.reasons) + "</ul></div>"]
    body.append("<h2>1. Leakage</h2><div class='wide'><table><tr><th>Check</th><th>Result</th><th>Evidence</th></tr>"
                + "".join(rows) + "</table></div>")
    if r.unseen:
        s, u = r.simple, r.unseen
        body.append("<h2>2 and 3. Simple baseline and unseen groups</h2>" + _chart(r)
                    + f'<p class="soft">ROC AUC. {u["groups"]} groups were each held out and scored by a pipeline fitted '
                    "again without them. Bars are 95% intervals from resampling whole groups. Against logistic "
                    f"regression the difference is {s['gain']:+.3f} ({s['gain_low']:+.3f} to {s['gain_high']:+.3f}).</p>")
        body.append("<h2>4. False-alarm load</h2>" + _alarms(r.alarms))
    if r.notes:
        body.append("<h2>Notes</h2><ul>" + "".join(f"<li>{escape(n)}</li>" for n in r.notes) + "</ul>")
    if r.per_group:
        worst = sorted(r.per_group, key=lambda g: -(g["false_alarm_rate"] or 0))
        lines = "".join(
            f"<tr><td>{escape(g['group'])}</td><td class='n'>{g['rows']}</td><td class='n'>{g['positives']}</td>"
            f"<td class='n'>{_num(g['false_alarm_rate'])}</td><td class='n'>{_num(g['recall'])}</td></tr>" for g in worst)
        body.append(f"<details><summary>All {len(worst)} unseen groups</summary><div class='wide'><table><tr><th>Group"
                    "</th><th class='n'>Rows</th><th class='n'>Positives</th><th class='n'>False-alarm rate</th>"
                    f"<th class='n'>Recall</th></tr>{lines}</table></div></details>")
    body.append("<h2>What this does not show</h2><p>Passing does not prove that the model is safe to deploy. The checks "
                "miss some leaks, and the unseen groups here may differ from the ones you will meet.</p>")
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>{escape(title)}: {r.verdict}</title><style>{CSS}</style><main>{''.join(body)}</main></html>")


def text(r):
    lines = [f"VERDICT: {r.verdict.upper()}"] + [f"  - {x}" for x in r.reasons]
    lines += [f"  * {f.title}: {f.detail}" for f in r.findings]
    if r.own:
        lines.append(f"  own test split AUC {_num(r.own['auc'])}")
    if r.alarms:
        a = r.alarms
        lines.append(f"  {a['false_per_1000']:.1f} false alarms per 1,000 items at a base rate of {a['base_rate']:.2%} "
                     f"({a['low']:.1f} to {a['high']:.1f}), recall {a['recall']:.1%}")
    return "\n".join(lines + [f"  note: {n}" for n in r.notes])
