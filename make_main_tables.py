"""Generate the three main numerical tables from archived CSV outputs."""
import csv
from pathlib import Path
R=Path(__file__).resolve().parent/'results'
def read(name):
    with open(R/name,newline='') as f:return list(csv.DictReader(f))
def output(name,rows):
    (R/name).write_text(''.join(' & '.join(map(str,row))+r'\\'+'\n' for row in rows)+r'\bottomrule'+'\n')
slopes=read('stability_slopes.csv')
output('main_sharp_table.tex',[[2*int(r['ell']),r['dimension']]+[f"{float(r[k]):.5f}" for k in ['theory_visible','visible','theory_distance','distance','spectral_excess']] for r in slopes])
a=[r for r in read('stability_shot_summary.csv') if int(r['budget'])==10**6]
al=read('stability_alias_summary.csv'); methods=['curve','jet','extra','contrast','critical','rayleigh']
rows=[['Near-invisible',100*len(a)]+[sum(int(r[m+'_accept']) for r in a) for m in methods]]
for kind,label in [('alias','Exact alias'),('null','Null')]:
    rr=[r for r in al if r['case']==kind]
    rows.append([label,100*len(rr)]+[sum(int(r[m+'_accept']) for r in rr) if m+'_accept' in rr[0] else '--' for m in methods])
output('main_probe_table.tex',rows)
g=read('generic_summary.csv')
output('main_generic_table.tex',[[r'$10^4$' if int(r['budget'])==10000 else r'$10^6$',r['noise'],'A' if r['arm']=='alternative' else 'N']+[r[m] for m in methods[:-1]] for r in g])
