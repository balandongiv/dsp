import os, re, json

print("Files in cwd:", os.listdir("."))
with open("storyboard.md", "r", encoding="utf-8") as f:
    raw = f.read()

lines = [l for l in raw.splitlines() if l.strip().startswith("|")]
print("Total table lines:", len(lines))

def split_md_row(line):
    # Split on unescaped |
    # First strip leading and trailing |
    s = line.strip()
    if s.startswith("|"): s = s[1:]
    if s.endswith("|"): s = s[:-1]
    parts = re.split(r'(?<!\\)\|', s)
    return [p.strip().replace(r'\|', '|').replace(r'\_', '_').replace(r'\[', '[').replace(r'\]', ']') for p in parts]

headers = split_md_row(lines[0])
print("Headers:", len(headers), headers)

rows = []
for line in lines[2:]:
    cells = split_md_row(line)
    if len(cells) != len(headers):
        print("MISMATCH:", len(cells), cells[:3])
    row = dict(zip(headers, cells))
    rows.append(row)

print("Parsed rows:", len(rows))
print("Statuses:", set(r["Status"] for r in rows))
print("Your comments:", [r["Your comment"] for r in rows if r["Your comment"]])
print("Controls:", [(r["No."], r["Slide ID (keep)"], r["Controls"]) for r in rows if r["Controls"]])
print("Slide kinds:", {k: sum(1 for r in rows if r["Slide kind"] == k) for k in set(r["Slide kind"] for r in rows)})
print("Topics:", {k: sum(1 for r in rows if r["Topic"] == k) for k in sorted(set(r["Topic"] for r in rows))})
print("First 3 rows keys check:", [(r["No."], r["Slide kind"], r["Topic"], r["Slide ID (keep)"]) for r in rows[:10]])
print("Last 5 rows:", [(r["No."], r["Slide kind"], r["Topic"], r["Slide ID (keep)"]) for r in rows[-5:]])