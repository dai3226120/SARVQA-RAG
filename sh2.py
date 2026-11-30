import json
b=json.load(open("/tmp/broader.json"))
urls={"RS-RegionSelect","RS-UFFM","RSVideo","filling-before-advancing","GeoVista","ptnet"}
for r in b:
    if "github.com" in r["title"].lower(): continue
    print(f"{'■' if r['published'] else '□'} {r['date']} | {r['venue']}")
    print(f"    {r['title'][:88]}")
    print(f"    声明: \"{r['phrase']}\"")
